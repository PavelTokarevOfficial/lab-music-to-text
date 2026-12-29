"""Fast non-neural vocal extractor.

The algorithm works on a stereo mix in six steps, using only NumPy and ffmpeg:

1. **Center extraction.** A vocal in a typical stereo mix sits in the centre
   (equal in both channels), while guitars, keys and reverb tails are spread
   wider. For every STFT bin we estimate inter-channel coherence and loudness
   balance, turn that into a soft centre mask and keep only the centre part.
2. **Steep low cut.** A zero-phase Butterworth-magnitude high-pass of order
   12 at 215 Hz removes bass and kick (-3 dB at 215 Hz, 72 dB/oct in the
   stopband, almost transparent from ~250 Hz up), so the chest range of the
   voice survives while sub-bass and the kick thump disappear.
3. **Harmonic emphasis (HPSS).** Median filtering along frequency removes
   broadband transients (drums, hi-hats, clicks); mixing in the harmonic mask
   suppresses percussive hits that also happen to sit in the centre.
4. **Gentle harmonic comb.** A YIN pitch tracker follows the vocal and a soft,
   shallow comb slightly favours the harmonic partials. It is weighted by YIN
   confidence, has a single fixed floor (0.40 below 200 Hz, 0.60 above
   500 Hz) and never switches on and off abruptly, so wrong pitch estimates
   only produce a mild tilt instead of metallic notches.
5. **Guarded spectral noise gate.** A per-bin floor estimated from the 25th
   percentile is subtracted softly, but only from bins that actually have a
   large gap between their floor and their peak. Steady tones, sustained
   vowels and pads are left alone. The gain is smoothed across frequency and
   time (fast close, slow open), which removes hiss without musical noise.
6. **Tone shaping, smoothing, normalisation and MP3 encoding.** Gentle
   zero-phase shelves add presence (+1.5 dB above 2.5 kHz) and air (+1.0 dB
   above 6 kHz) back to the mask so the voice does not sound dull. The mask is
   smoothed over time to suppress frame-to-frame flicker, the result is
   peak-normalised and encoded with ffmpeg to 44.1 kHz stereo MP3, 192 kbit/s.

There are no neural networks, no model downloads and no GPU/CPU warm-up: a
20-second clip is processed in under two seconds on a laptop CPU, a 4-minute
track in about 18 seconds. All heavy operations are chunked over time, so
memory stays well below 1 GB even for multi-minute tracks.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SR = 44100
N_FFT = 2048
HOP = 512

# Centre mask.
COHERENCE_THRESHOLD = 0.25

# Steep zero-phase low cut (Butterworth magnitude, 6 * order dB/oct) and tone shaping.
LOW_CUT_HZ = 215.0
LOW_CUT_ORDER = 12
PRESENCE_FREQ_HZ = 2500.0
PRESENCE_GAIN_DB = 1.5
AIR_FREQ_HZ = 6000.0
AIR_GAIN_DB = 1.0

# Harmonic/percussive separation.
HARMONIC_MEDIAN_FRAMES = 3
PERCUSSIVE_MEDIAN_BINS = 13
HARMONIC_WEIGHT = 0.70
HARMONIC_EXPONENT = 2.0

# Gentle harmonic comb driven by YIN pitch tracking.
YIN_FMIN = 80.0
YIN_FMAX = 700.0
YIN_THRESHOLD = 0.15
YIN_CHUNK_FRAMES = 256
F0_MEDIAN_FRAMES = 5
COMB_FLOOR_LOW_HZ = 0.40
COMB_FLOOR_HIGH_HZ = 0.60
COMB_FLOOR_RAMP_START_HZ = 200.0
COMB_FLOOR_RAMP_END_HZ = 500.0
COMB_SIGMA = 0.09
COMB_MIN_SIGMA_HZ = 18.0
COMB_CONFIDENCE_LO = 0.15
COMB_CONFIDENCE_HI = 0.35
COMB_CONFIDENCE_SMOOTH_FRAMES = 5

# Guarded spectral noise gate.
NOISE_GATE_PERCENTILE = 25
NOISE_GATE_PEAK_PERCENTILE = 90
NOISE_GATE_OVERSUBTRACT = 2.5
NOISE_GATE_FLOOR = 0.25
# A bin is gated only when floor / peak is below TRIGGER_HI (fully at TRIGGER_LO).
# Steady tones and pads have a high floor-to-peak ratio and are left untouched.
NOISE_GATE_TRIGGER_LO = 0.55
NOISE_GATE_TRIGGER_HI = 0.80
NOISE_GATE_TRIGGER_SMOOTH_BINS = 3
NOISE_GATE_LOW_CUT_HZ = 200.0
# Gain smoothing: close quickly (stop noise), open slowly (avoid pumping).
NOISE_GATE_CLOSE_FRAMES = 1.0
NOISE_GATE_OPEN_FRAMES = 8.0
NOISE_GATE_SMOOTH_FRAMES = 5
NOISE_GATE_SMOOTH_BINS = 3
# If the masked track has almost no dynamics (steady test tone, continuous
# drone), the floor is close to the signal and gating would erase it. Disable
# the gate smoothly for such signals.
NOISE_GATE_MIN_DYNAMIC_DB = 3.0
NOISE_GATE_FULL_DYNAMIC_DB = 9.0

# Final mask smoothing over time (3 frames = 35 ms) suppresses frame flicker.
MASK_SMOOTH_FRAMES = 3

TARGET_PEAK = 0.92
OUTPUT_BITRATE = "192k"
HPSS_CHUNK_FRAMES = 1024

ALGORITHM_INFO = {
    "id": "center_harmonic",
    "name": "Центр + гармоника + мягкий гребень",
    "summary": (
        "Без нейросетей: центр-канал, крутой срез низа, гармоническая "
        "фильтрация, мягкий гребень по тону и щадящий шумовой порог."
    ),
}


class SeparationError(Exception):
    """Raised when ffmpeg or the DSP pipeline fails."""


def _decode_stereo(source: Path) -> np.ndarray:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(source),
        "-vn",
        "-f",
        "f32le",
        "-ac",
        "2",
        "-ar",
        str(SR),
        "pipe:1",
    ]
    try:
        with tempfile.TemporaryFile() as raw_file:
            result = subprocess.run(
                command,
                stdout=raw_file,
                stderr=subprocess.PIPE,
                timeout=300,
            )
            if result.returncode != 0:
                details = (result.stderr or b"").decode("utf-8", "replace").strip().splitlines()
                reason = details[-1] if details else "ошибка ffmpeg"
                raise SeparationError(f"Не удалось декодировать аудио ({reason[:180]})")
            raw_file.seek(0)
            samples = np.fromfile(raw_file, dtype=np.float32)
    except FileNotFoundError as exc:  # pragma: no cover - depends on environment
        raise SeparationError("ffmpeg не установлен в окружении") from exc
    except subprocess.TimeoutExpired as exc:
        raise SeparationError("ffmpeg не успел декодировать файл") from exc
    if samples.size < 2:
        raise SeparationError("В аудиофайле нет звука")
    samples = samples[: samples.size - samples.size % 2]
    return samples.reshape(-1, 2).T


def _encode_mp3(destination: Path, audio: np.ndarray) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = np.ascontiguousarray(audio.T.astype(np.float32, copy=False)).tobytes()
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(SR),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-c:a",
        "libmp3lame",
        "-b:a",
        OUTPUT_BITRATE,
        str(destination),
    ]
    try:
        result = subprocess.run(command, input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise SeparationError("ffmpeg не успел сохранить MP3") from exc
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size == 0:
        details = (result.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        reason = details[-1] if details else "ошибка ffmpeg"
        raise SeparationError(f"Не удалось сохранить MP3 ({reason[:180]})")


def _stft(channel: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Return an ``(bins, frames)`` complex64 STFT, computed in frame chunks."""
    padded = np.pad(channel, (N_FFT, N_FFT), mode="constant")
    frames = sliding_window_view(padded, N_FFT)[::HOP]
    frames_count = frames.shape[0]
    spectrum = np.empty((N_FFT // 2 + 1, frames_count), dtype=np.complex64)
    for start in range(0, frames_count, HPSS_CHUNK_FRAMES):
        end = min(start + HPSS_CHUNK_FRAMES, frames_count)
        block = frames[start:end] * window
        spectrum[:, start:end] = np.fft.rfft(block, axis=1).astype(np.complex64).T
    return spectrum


def _overlap_norm(frames_count: int, window: np.ndarray) -> np.ndarray:
    total = N_FFT + HOP * (frames_count - 1)
    norm = np.zeros(total, dtype=np.float32)
    window_sq = window * window
    for index in range(frames_count):
        start = index * HOP
        norm[start : start + N_FFT] += window_sq
    return np.maximum(norm, 1e-8, out=norm)


def _overlap_add_block(output: np.ndarray, block: np.ndarray, window: np.ndarray, start_frame: int) -> None:
    for offset in range(block.shape[0]):
        begin = (start_frame + offset) * HOP
        output[begin : begin + N_FFT] += block[offset] * window


def _istft(spectrum: np.ndarray, length: int, window: np.ndarray, norm: np.ndarray) -> np.ndarray:
    """Inverse STFT into a length-``length`` signal using a precomputed overlap norm."""
    frames_count = spectrum.shape[1]
    total = norm.size
    output = np.zeros(total, dtype=np.float32)
    for start in range(0, frames_count, HPSS_CHUNK_FRAMES):
        end = min(start + HPSS_CHUNK_FRAMES, frames_count)
        block = np.fft.irfft(spectrum[:, start:end].T, n=N_FFT, axis=1).astype(np.float32)
        _overlap_add_block(output, block, window, start)
    output /= norm
    return output[N_FFT : N_FFT + length]


def _istft_masked_mid(
    left: np.ndarray,
    right: np.ndarray,
    mask: np.ndarray,
    length: int,
    window: np.ndarray,
    norm: np.ndarray,
) -> np.ndarray:
    """ISTFT of the masked mid signal without materialising its full spectrum."""
    frames_count = left.shape[1]
    output = np.zeros(norm.size, dtype=np.float32)
    for start in range(0, frames_count, HPSS_CHUNK_FRAMES):
        end = min(start + HPSS_CHUNK_FRAMES, frames_count)
        mid = (left[:, start:end] + right[:, start:end]) * (0.5 * mask[:, start:end])
        block = np.fft.irfft(mid.T, n=N_FFT, axis=1).astype(np.float32)
        _overlap_add_block(output, block, window, start)
    output /= norm
    return output[N_FFT : N_FFT + length]


def _median_axis(values: np.ndarray, size: int, axis: int) -> np.ndarray:
    pad = size // 2
    pad_width = [(0, 0), (0, 0)]
    pad_width[axis] = (pad, pad)
    padded = np.pad(values, pad_width, mode="edge")
    windows = sliding_window_view(padded, size, axis=axis)
    return np.median(windows, axis=-1).astype(np.float32, copy=False)


def _smooth_1d(values: np.ndarray, size: int, mode: str = "mean") -> np.ndarray:
    """Edge-padded moving average or median of a 1-D array."""
    if size <= 1 or values.size == 0:
        return values.astype(np.float32, copy=False)
    pad = size // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    windows = sliding_window_view(padded, size)
    if mode == "median":
        return np.median(windows, axis=-1).astype(np.float32, copy=False)
    return np.mean(windows, axis=-1).astype(np.float32, copy=False)


def _smooth_axis0(block: np.ndarray, size: int) -> np.ndarray:
    """Edge-padded moving average along the frequency axis of a (bins, frames) block."""
    if size <= 1:
        return block
    pad = size // 2
    padded = np.pad(block, ((pad, pad), (0, 0)), mode="edge")
    windows = sliding_window_view(padded, size, axis=0)
    return np.mean(windows, axis=-1).astype(np.float32, copy=False)


def _frequencies() -> np.ndarray:
    return np.fft.rfftfreq(N_FFT, 1.0 / SR)[:, None].astype(np.float32)


def _low_cut_curve(frequencies: np.ndarray) -> np.ndarray:
    """Zero-phase Butterworth-magnitude high-pass: -3 dB at fc, 6*order dB/oct."""
    f = np.maximum(frequencies.astype(np.float64), 1e-3)
    ratio = (LOW_CUT_HZ / f) ** (2 * LOW_CUT_ORDER)
    np.minimum(ratio, 1e24, out=ratio)
    return (1.0 / np.sqrt(1.0 + ratio)).astype(np.float32)


def _tone_curve(frequencies: np.ndarray) -> np.ndarray:
    """Gentle zero-phase high shelves that restore presence and air."""
    f = np.maximum(frequencies.astype(np.float64), 1e-3)
    curve = np.ones_like(f)
    for cutoff, gain_db in ((PRESENCE_FREQ_HZ, PRESENCE_GAIN_DB), (AIR_FREQ_HZ, AIR_GAIN_DB)):
        if gain_db != 0.0:
            shelf = 1.0 / (1.0 + (cutoff / f) ** 2)
            curve *= 10.0 ** (gain_db * shelf / 20.0)
    return curve.astype(np.float32)


def _center_mask(left: np.ndarray, right: np.ndarray, spectral_curve: np.ndarray) -> np.ndarray:
    """Soft mask from inter-channel coherence, loudness balance and spectral shaping."""
    frames = left.shape[1]
    mask = np.empty(left.shape, dtype=np.float32)
    span = 1.0 - COHERENCE_THRESHOLD
    for start in range(0, frames, HPSS_CHUNK_FRAMES):
        end = min(start + HPSS_CHUNK_FRAMES, frames)
        l = left[:, start:end]
        r = right[:, start:end]
        power_l = l.real * l.real + l.imag * l.imag
        power_r = r.real * r.real + r.imag * r.imag
        cross = l.real * r.real + l.imag * r.imag
        coherence = np.clip((2.0 * cross) / (power_l + power_r + 1e-12), 0.0, 1.0)
        mag_l = np.sqrt(power_l)
        mag_r = np.sqrt(power_r)
        balance = 1.0 - np.abs(mag_l - mag_r) / (mag_l + mag_r + 1e-9)
        score = coherence * balance
        block = np.clip((score - COHERENCE_THRESHOLD) / span, 0.0, 1.0)
        block *= spectral_curve
        mask[:, start:end] = block
    return mask


def _apply_harmonic_weight(mask: np.ndarray, left: np.ndarray, right: np.ndarray) -> None:
    """Multiply ``mask`` by the HPSS harmonic weight, chunk by chunk."""
    frames = mask.shape[1]
    half = HARMONIC_MEDIAN_FRAMES // 2
    for start in range(0, frames, HPSS_CHUNK_FRAMES):
        end = min(start + HPSS_CHUNK_FRAMES, frames)
        ctx_start = max(0, start - half)
        ctx_end = min(frames, end + half)
        l = left[:, ctx_start:ctx_end]
        r = right[:, ctx_start:ctx_end]
        magnitude = np.sqrt(
            0.5 * (l.real * l.real + l.imag * l.imag + r.real * r.real + r.imag * r.imag)
        )
        harmonic = _median_axis(magnitude, HARMONIC_MEDIAN_FRAMES, axis=1)
        percussive = _median_axis(magnitude, PERCUSSIVE_MEDIAN_BINS, axis=0)
        del magnitude
        harmonic_sq = harmonic * harmonic
        fraction = harmonic_sq / (harmonic_sq + percussive * percussive + 1e-12)
        del harmonic, percussive, harmonic_sq
        if HARMONIC_EXPONENT != 1.0:
            fraction = fraction ** HARMONIC_EXPONENT
        fraction *= HARMONIC_WEIGHT
        fraction += 1.0 - HARMONIC_WEIGHT
        mask[:, start:end] *= fraction[:, start - ctx_start : end - ctx_start]
        del fraction


def _estimate_f0(mono: np.ndarray, frames_count: int) -> tuple[np.ndarray, np.ndarray]:
    """YIN pitch tracker aligned with the STFT frames.

    Returns ``(f0, confidence)`` where confidence is the minimum normalised
    difference (lower is more periodic). The first *local minimum* below the
    threshold is chosen rather than the first crossing, which removes the
    short-lag bias of a plain first-crossing rule on high notes.
    """
    padded = np.pad(mono, (N_FFT, N_FFT), mode="constant")
    tau_min = max(1, int(np.floor(SR / YIN_FMAX)))
    tau_max = min(int(np.ceil(SR / YIN_FMIN)), N_FFT - 2)
    lags = np.arange(tau_max + 1, dtype=np.float64)
    offsets = np.arange(-2, 3)
    out = np.empty(frames_count, dtype=np.float32)
    confidence = np.empty(frames_count, dtype=np.float32)
    nfft = 2 * N_FFT
    window_samples = np.arange(N_FFT)

    for start in range(0, frames_count, YIN_CHUNK_FRAMES):
        end = min(start + YIN_CHUNK_FRAMES, frames_count)
        block = end - start
        indices = (np.arange(start, end) * HOP)[:, None] + window_samples[None, :]
        frames = padded[indices].astype(np.float64)
        frames -= frames.mean(axis=1, keepdims=True)
        spectrum = np.fft.rfft(frames, n=nfft, axis=1)
        power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
        del spectrum
        autocorr = np.fft.irfft(power, n=nfft, axis=1)[:, : tau_max + 1]
        del power
        squares = frames * frames
        suffix = np.cumsum(squares[:, ::-1], axis=1)[:, ::-1]
        zero_energy = suffix[:, 0]
        difference = zero_energy[:, None] + suffix[:, : tau_max + 1] - 2.0 * autocorr
        difference[:, 0] = 0.0
        del autocorr, squares, suffix
        cumulative = np.cumsum(difference[:, 1:], axis=1)
        normalized = np.ones_like(difference)
        normalized[:, 1:] = difference[:, 1:] * lags[1:][None, :] / np.maximum(cumulative, 1e-12)
        del difference, cumulative
        segment = normalized[:, tau_min : tau_max + 1]
        middle = segment[:, 1:-1]
        local_min = (middle <= segment[:, :-2]) & (middle <= segment[:, 2:]) & (middle < YIN_THRESHOLD)
        has_dip = local_min.any(axis=1)
        first_idx = np.argmax(local_min, axis=1) + 1
        best_idx = np.argmin(segment, axis=1)
        tau = tau_min + np.where(has_dip, first_idx, best_idx)
        # Refine around the chosen lag by checking +/-2 lags.
        rows = np.arange(block)[:, None]
        neighbours = np.clip(tau[:, None] + offsets[None, :], tau_min, tau_max)
        local = normalized[rows, neighbours]
        tau = tau + offsets[np.argmin(local, axis=1)]
        row_index = np.arange(block)
        value = normalized[row_index, tau]
        left_value = normalized[row_index, np.clip(tau - 1, 0, tau_max)]
        right_value = normalized[row_index, np.clip(tau + 1, 0, tau_max)]
        denom = left_value - 2.0 * value + right_value
        safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
        shift = np.where(np.abs(denom) > 1e-12, 0.5 * (left_value - right_value) / safe_denom, 0.0)
        shift = np.clip(shift, -0.5, 0.5)
        out[start:end] = (SR / (tau + shift)).astype(np.float32)
        confidence[start:end] = value.astype(np.float32)
        del frames, normalized, segment, middle, local_min, neighbours, local
    return out, confidence


def _apply_harmonic_comb(
    mask: np.ndarray,
    f0: np.ndarray,
    confidence: np.ndarray,
    frequencies: np.ndarray,
) -> None:
    """Multiply ``mask`` by a shallow, confidence-weighted comb around f0 harmonics."""
    f0 = _smooth_1d(f0, F0_MEDIAN_FRAMES, "median")
    voiced = np.clip(
        (COMB_CONFIDENCE_HI - confidence) / (COMB_CONFIDENCE_HI - COMB_CONFIDENCE_LO),
        0.0,
        1.0,
    ).astype(np.float32, copy=False)
    voiced = _smooth_1d(voiced, COMB_CONFIDENCE_SMOOTH_FRAMES, "mean")
    frames = mask.shape[1]
    sigma = np.maximum(COMB_SIGMA * frequencies, COMB_MIN_SIGMA_HZ).astype(np.float32)
    ramp = np.clip(
        (frequencies - COMB_FLOOR_RAMP_START_HZ)
        / max(COMB_FLOOR_RAMP_END_HZ - COMB_FLOOR_RAMP_START_HZ, 1e-6),
        0.0,
        1.0,
    )
    floor = (COMB_FLOOR_LOW_HZ + (COMB_FLOOR_HIGH_HZ - COMB_FLOOR_LOW_HZ) * ramp).astype(np.float32)
    for start in range(0, frames, HPSS_CHUNK_FRAMES):
        end = min(start + HPSS_CHUNK_FRAMES, frames)
        pitch = f0[start:end][None, :]
        quotient = frequencies / (pitch + 1e-6)
        distance = np.abs(quotient - np.round(quotient)) * pitch
        comb = floor + (1.0 - floor) * np.exp(-0.5 * (distance / sigma) ** 2)
        strength = voiced[start:end][None, :]
        comb = 1.0 - strength * (1.0 - comb)
        mask[:, start:end] *= comb.astype(np.float32)
        del pitch, quotient, distance, comb


def _masked_magnitude(
    left: np.ndarray,
    right: np.ndarray,
    mask: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    l = left[:, start:end]
    r = right[:, start:end]
    magnitude = np.sqrt(0.5 * (l.real * l.real + l.imag * l.imag + r.real * r.real + r.imag * r.imag))
    magnitude *= mask[:, start:end]
    return magnitude


def _percentile_indices(percent: float, frames: int) -> tuple[int, int, float]:
    position = (percent / 100.0) * (frames - 1)
    low = int(np.floor(position))
    high = min(low + 1, frames - 1)
    return low, high, position - low


def _apply_noise_gate(
    mask: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    frequencies: np.ndarray,
) -> None:
    """Guarded, smoothed spectral floor subtraction applied in place to ``mask``."""
    frames = mask.shape[1]
    bins = mask.shape[0]
    magnitude = np.empty(mask.shape, dtype=np.float32)
    energy = np.empty(frames, dtype=np.float64)
    dynamic_band = (frequencies[:, 0] >= 120.0) & (frequencies[:, 0] <= 7000.0)
    for start in range(0, frames, HPSS_CHUNK_FRAMES):
        end = min(start + HPSS_CHUNK_FRAMES, frames)
        block = _masked_magnitude(left, right, mask, start, end)
        magnitude[:, start:end] = block
        energy[start:end] = np.sum(block[dynamic_band, :] ** 2, axis=0, dtype=np.float64)
        del block

    # Dynamic range of interior frames (the padded edges are not representative).
    edge = min(4, frames // 4)
    interior = energy[edge : frames - edge] if frames - 2 * edge >= 8 else energy
    p90, p10 = np.percentile(interior, [90.0, 10.0]) if interior.size else (0.0, 0.0)
    dynamic_db = 10.0 * np.log10((p90 + 1e-12) / (p10 + 1e-12)) if p90 > 0 else 0.0
    del energy
    strength = (dynamic_db - NOISE_GATE_MIN_DYNAMIC_DB) / (
        NOISE_GATE_FULL_DYNAMIC_DB - NOISE_GATE_MIN_DYNAMIC_DB
    )
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        del magnitude
        return

    # Per-bin floor (25th percentile) and peak (90th percentile) via one in-place partition.
    low_q, high_q, frac_q = _percentile_indices(NOISE_GATE_PERCENTILE, frames)
    low_p, high_p, frac_p = _percentile_indices(NOISE_GATE_PEAK_PERCENTILE, frames)
    kth = sorted({low_q, high_q, low_p, high_p})
    magnitude.partition(kth, axis=1)
    noise = magnitude[:, low_q] * (1.0 - frac_q) + magnitude[:, high_q] * frac_q
    peak = magnitude[:, low_p] * (1.0 - frac_p) + magnitude[:, high_p] * frac_p
    del magnitude

    # Guard: only bins with a real contrast between floor and peak are gated.
    contrast = noise / np.maximum(peak, 1e-9)
    guard = np.clip(
        (NOISE_GATE_TRIGGER_HI - contrast) / (NOISE_GATE_TRIGGER_HI - NOISE_GATE_TRIGGER_LO),
        0.0,
        1.0,
    ).astype(np.float32)
    guard = _smooth_1d(guard, NOISE_GATE_TRIGGER_SMOOTH_BINS, "mean")[:, None]
    band = (frequencies[:, 0] >= NOISE_GATE_LOW_CUT_HZ).astype(np.float32)[:, None]
    guard *= band
    noise = noise.astype(np.float32)[:, None]

    over = NOISE_GATE_OVERSUBTRACT * strength
    floor = NOISE_GATE_FLOOR
    close_coeff = np.float32(1.0 - np.exp(-1.0 / max(NOISE_GATE_CLOSE_FRAMES, 1e-3)))
    open_coeff = np.float32(1.0 - np.exp(-1.0 / max(NOISE_GATE_OPEN_FRAMES, 1e-3)))
    pad = NOISE_GATE_SMOOTH_FRAMES // 2
    state = None
    history = None
    for start in range(0, frames, HPSS_CHUNK_FRAMES):
        end = min(start + HPSS_CHUNK_FRAMES, frames)
        count = end - start
        ctx_end = min(frames, end + pad)
        block = _masked_magnitude(left, right, mask, start, ctx_end)
        ratio = noise / np.maximum(block, 1e-9)
        del block
        gain = np.sqrt(np.maximum(1.0 - over * ratio * ratio, 0.0))
        del ratio
        np.maximum(gain, floor, out=gain)
        gain = 1.0 - (1.0 - gain) * guard
        if state is None:
            state = gain[:, 0].copy()
        released = np.empty_like(gain)
        for index in range(ctx_end - start):
            target = gain[:, index]
            coeff = np.where(target < state, close_coeff, open_coeff).astype(np.float32)
            state = state + (target - state) * coeff
            released[:, index] = state
        del gain

        # Centred time smoothing using previous frames (history) and look-ahead.
        if pad > 0:
            buffer = np.empty((bins, count + 2 * pad), dtype=np.float32)
            if start > 0:
                buffer[:, :pad] = history
            else:
                buffer[:, :pad] = released[:, :1]
            buffer[:, pad : pad + count] = released[:, :count]
            right_context = ctx_end - end
            if right_context > 0:
                buffer[:, pad + count : pad + count + right_context] = released[:, count:]
            if right_context < pad:
                buffer[:, pad + count + right_context :] = released[:, count - 1 : count]
            gain = np.mean(sliding_window_view(buffer, NOISE_GATE_SMOOTH_FRAMES, axis=1), axis=-1)
            del buffer
        else:
            gain = released[:, :count]
        if NOISE_GATE_SMOOTH_BINS > 1:
            gain = _smooth_axis0(gain.astype(np.float32, copy=False), NOISE_GATE_SMOOTH_BINS)
        mask[:, start:end] *= gain
        if end < frames:
            history = released[:, count - pad : count].copy() if pad > 0 else None
            state = released[:, count - 1].copy()
        del released, gain


def _smooth_mask_time(mask: np.ndarray, size: int) -> None:
    """Edge-padded moving average along the frame axis, applied in place and chunked."""
    pad = size // 2
    if pad <= 0:
        return
    frames = mask.shape[1]
    bins = mask.shape[0]
    previous = None
    for start in range(0, frames, HPSS_CHUNK_FRAMES):
        end = min(start + HPSS_CHUNK_FRAMES, frames)
        count = end - start
        ext = np.empty((bins, count + 2 * pad), dtype=np.float32)
        if start > 0:
            ext[:, :pad] = previous
        else:
            ext[:, :pad] = mask[:, start : start + 1]
        ext[:, pad : pad + count] = mask[:, start:end]
        if end < frames:
            ext[:, pad + count :] = mask[:, end : min(frames, end + pad)]
            previous = mask[:, end - pad : end].copy()
        else:
            ext[:, pad + count :] = mask[:, end - 1 : end]
        mask[:, start:end] = np.mean(sliding_window_view(ext, size, axis=1), axis=-1)
        del ext


def extract_vocals(source: Path, destination: Path) -> float:
    """Extract a vocal stem from ``source`` and write MP3 to ``destination``.

    Returns the wall-clock time spent on decoding, DSP and encoding.
    """
    started = time.perf_counter()
    audio = _decode_stereo(source)
    length = audio.shape[1]

    window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    left = _stft(audio[0], window)
    right = _stft(audio[1], window)
    del audio

    frequencies = _frequencies()
    low_cut = _low_cut_curve(frequencies)
    mask = _center_mask(left, right, low_cut)
    del low_cut
    _apply_harmonic_weight(mask, left, right)

    norm = _overlap_norm(left.shape[1], window)
    mono = _istft_masked_mid(left, right, mask, length, window, norm)
    f0, confidence = _estimate_f0(mono, left.shape[1])
    del mono
    _apply_harmonic_comb(mask, f0, confidence, frequencies)
    del f0, confidence
    _apply_noise_gate(mask, left, right, frequencies)
    mask *= _tone_curve(frequencies)
    del frequencies
    _smooth_mask_time(mask, MASK_SMOOTH_FRAMES)

    left *= mask
    right *= mask
    del mask

    output = np.empty((2, length), dtype=np.float32)
    output[0] = _istft(left, length, window, norm)
    del left
    output[1] = _istft(right, length, window, norm)
    del right, norm

    peak = float(np.max(np.abs(output))) if output.size else 0.0
    if peak > 1e-6:
        output *= TARGET_PEAK / peak

    _encode_mp3(destination, output)
    return time.perf_counter() - started
