from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest

from app import audio_utils, config
from app.main import _clean_filename, _content_disposition, _parse_range
from app.separator import SeparationError, extract_vocals

from conftest import WAV_BYTES, make_wav_bytes

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe are not installed",
)


# ----------------------------------------------------------------- range parsing
@pytest.mark.parametrize(
    ("header", "size", "expected"),
    [
        ("bytes=0-99", 1000, (0, 99)),
        ("bytes=0-0", 1000, (0, 0)),
        ("bytes=500-", 1000, (500, 999)),
        ("bytes=-100", 1000, (900, 999)),
        ("bytes=-5000", 1000, (0, 999)),
        ("bytes=0-5000", 1000, (0, 999)),
        ("bytes=999-999", 1000, (999, 999)),
        ("bytes=0-10,20-30", 1000, (0, 10)),
        ("  bytes= 10 - 20 ", 1000, (10, 20)),
        ("bytes=-1", 1000, (999, 999)),
        ("bytes=0-", 1, (0, 0)),
    ],
)
def test_parse_range_valid(header: str, size: int, expected: tuple[int, int]) -> None:
    assert _parse_range(header, size) == expected


@pytest.mark.parametrize(
    ("header", "size"),
    [
        ("bytes=1000-", 1000),
        ("bytes=500-400", 1000),
        ("bytes=-0", 1000),
        ("bytes=-", 1000),
        ("bytes=", 1000),
        ("bytes=abc-def", 1000),
        ("items=0-10", 1000),
        ("0-10", 1000),
        ("bytes=0-10", 0),
        ("bytes=1000-1000", 1000),
    ],
)
def test_parse_range_invalid(header: str, size: int) -> None:
    assert _parse_range(header, size) is None


# ----------------------------------------------------------------- upload helpers
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("song.mp3", "song.mp3"),
        ("C:\\Users\\me\\Music\\Track 01.flac", "Track 01.flac"),
        ("../../etc/passwd", "passwd"),
        ("  ..hidden...  ", "hidden"),
        ("bad\x00name\n.mp3", "badname.mp3"),
        ("", "track"),
        ("...", "track"),
        ("C:\\folder\\", "track"),
    ],
)
def test_clean_filename(raw: str, expected: str) -> None:
    assert _clean_filename(raw) == expected


def test_clean_filename_truncates_but_keeps_extension() -> None:
    cleaned = _clean_filename("a" * 300 + ".mp3")
    assert len(cleaned) == 200
    assert cleaned.endswith(".mp3")

    cleaned_no_ext = _clean_filename("b" * 300)
    assert len(cleaned_no_ext) == 200


def test_content_disposition_encodes_unicode_and_quotes() -> None:
    header = _content_disposition('Кино — "Звезда" по имени Солнце.flac')
    assert header.startswith('attachment; filename="')
    assert "filename*=UTF-8''" in header
    encoded = header.split("filename*=UTF-8''", 1)[1]
    assert encoded == quote('Кино — "Звезда" по имени Солнце.flac', safe="")
    ascii_part = header.split('filename="', 1)[1].split('"', 1)[0]
    assert ascii_part.isascii()
    assert "\\" not in ascii_part and "/" not in ascii_part


def test_format_error_is_single_line_and_bounded() -> None:
    message = audio_utils.format_error(RuntimeError("line one\nline two " + "x" * 2000))
    assert "\n" not in message
    assert len(message) <= 800
    assert message.startswith("RuntimeError: ")


# ----------------------------------------------------------------- ffmpeg-backed
@requires_ffmpeg
def test_probe_audio_returns_metadata(tmp_path: Path) -> None:
    source = tmp_path / "tone.wav"
    source.write_bytes(make_wav_bytes(seconds=1.2, sample_rate=8000))
    probe = audio_utils.probe_audio(source)
    assert probe.duration_sec == pytest.approx(1.2, abs=0.05)
    assert probe.sample_rate == 8000
    assert probe.channels == 1
    assert probe.codec == "pcm_s16le"
    assert probe.format_name == "wav"
    assert probe.bitrate and probe.bitrate > 0


@requires_ffmpeg
def test_probe_audio_rejects_garbage_without_leaking_container_paths(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"definitely not an mp3 file" * 10)
    with pytest.raises(audio_utils.AudioError) as excinfo:
        audio_utils.probe_audio(broken)
    assert str(broken) not in str(excinfo.value)


@requires_ffmpeg
def test_prepare_playback_keeps_browser_formats_and_transcodes_others(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(WAV_BYTES)
    playback, mime = audio_utils.prepare_playback(source, ".wav", tmp_path)
    assert playback == source
    assert mime == "audio/wav"

    aiff = tmp_path / "source.aiff"
    aiff.write_bytes(WAV_BYTES)
    converted, converted_mime = audio_utils.prepare_playback(aiff, ".aiff", tmp_path)
    assert converted == tmp_path / "playback.mp3"
    assert converted.is_file() and converted.stat().st_size > 0
    assert converted_mime == "audio/mpeg"


# ----------------------------------------------------------------- fast DSP extractor
def _write_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray, sample_rate: int = 44100) -> None:
    import wave

    interleaved = np.stack([left, right], axis=1)
    pcm = np.clip(interleaved, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def _decode_with_ffmpeg(path: Path, sample_rate: int = 44100) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sample_rate), "pipe:1"],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)


def _tone_amplitude(signal: np.ndarray, segment: slice, freq: float, sample_rate: int = 44100) -> float:
    """Least-squares amplitude of a sinusoid at ``freq`` inside ``segment``."""
    part = np.asarray(signal[segment], dtype=np.float64)
    t = np.arange(part.size) / sample_rate
    basis = np.stack([np.sin(2 * np.pi * freq * t), np.cos(2 * np.pi * freq * t)], axis=1)
    coef = np.linalg.lstsq(basis, part, rcond=None)[0]
    return float(np.hypot(coef[0], coef[1]))


@requires_ffmpeg
def test_extract_vocals_keeps_center_and_suppresses_side_signal(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr * 2) / sr
    center = 0.35 * np.sin(2 * np.pi * 440 * t)  # centre-panned "voice"
    side = 0.35 * np.sin(2 * np.pi * 1500 * t)  # hard-panned wide "guitar"
    source = tmp_path / "source.wav"
    _write_stereo_wav(source, center + side, center - side)
    destination = tmp_path / "vocals.mp3"

    started = time.perf_counter()
    elapsed = extract_vocals(source, destination)
    wall = time.perf_counter() - started
    assert destination.is_file() and destination.stat().st_size > 1000
    assert elapsed == pytest.approx(wall, abs=0.3)
    assert wall < 5.0

    output = _decode_with_ffmpeg(destination)
    assert output.shape[0] == pytest.approx(2 * sr, abs=2000)
    mono = output.mean(axis=1)
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
    freqs = np.fft.rfftfreq(mono.size, 1 / sr)

    def band_energy(hz: float, width: float = 8.0) -> float:
        mask = np.abs(freqs - hz) <= width
        return float(np.sqrt(np.mean(spectrum[mask] ** 2)))

    assert band_energy(440) > 5 * band_energy(1500)


@requires_ffmpeg
def test_extract_vocals_cuts_low_frequencies(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr * 2) / sr
    bass = 0.4 * np.sin(2 * np.pi * 60 * t)
    voice = 0.25 * np.sin(2 * np.pi * 600 * t)
    source = tmp_path / "source.wav"
    _write_stereo_wav(source, bass + voice, bass + voice)
    destination = tmp_path / "vocals.mp3"
    extract_vocals(source, destination)

    output = _decode_with_ffmpeg(destination).mean(axis=1)
    spectrum = np.abs(np.fft.rfft(output * np.hanning(output.size)))
    freqs = np.fft.rfftfreq(output.size, 1 / sr)

    def band_energy(hz: float, width: float = 8.0) -> float:
        mask = np.abs(freqs - hz) <= width
        return float(np.sqrt(np.mean(spectrum[mask] ** 2)))

    # The steep 12th-order low cut keeps the 600 Hz "voice" more than 60 dB
    # above a 60 Hz bass line (the gentle 2nd-order cut gave only ~42 dB).
    assert band_energy(600) > 1000 * band_energy(60)


@requires_ffmpeg
def test_extract_vocals_keeps_steady_tone_in_noise(tmp_path: Path) -> None:
    """A steady tone plus white noise must gain SNR instead of losing it.

    A hard per-bin noise gate used to strip sustained harmonics and leave
    metallic leftovers: 440 Hz + white noise at 12 dB came out at ~2.5 dB.
    """
    sr = 44100
    rng = np.random.default_rng(0)
    t = np.arange(sr * 4) / sr
    tone = np.sin(2 * np.pi * 440 * t)
    noise = rng.standard_normal(t.size)
    noise *= np.sqrt(np.mean(tone**2) / np.mean(noise**2)) * 10 ** (-12.0 / 20.0)
    signal = ((tone + noise) * 0.3).astype(np.float32)
    source = tmp_path / "tone_noise.wav"
    _write_stereo_wav(source, signal, signal)
    destination = tmp_path / "vocals.mp3"
    extract_vocals(source, destination)

    output = _decode_with_ffmpeg(destination).mean(axis=1)
    inner = output[int(0.5 * sr) : -int(0.5 * sr)]
    power = np.abs(np.fft.rfft(inner)) ** 2
    freqs = np.fft.rfftfreq(inner.size, 1.0 / sr)
    tone_band = np.abs(freqs - 440.0) <= 15.0
    snr_db = 10.0 * np.log10(power[tone_band].sum() / (power[~tone_band].sum() + 1e-20))
    assert snr_db > 12.0


@requires_ffmpeg
def test_extract_vocals_keeps_steady_tone_when_gate_is_active(tmp_path: Path) -> None:
    """Loud high-band bursts activate the gate, but a steady centre tone must survive.

    The old gate lowered every steady bin to its 0.1 floor (-20 dB) as soon as
    the track had enough dynamics, which sounded like a dropping phone call.
    """
    sr = 44100
    t = np.arange(int(sr * 2.6)) / sr
    tone = 0.1 * np.sin(2 * np.pi * 440 * t)
    bursts = np.zeros(t.size)
    for start in (0.2, 1.7):
        a = int(start * sr)
        b = a + int(0.5 * sr)
        local = np.arange(b - a) / sr
        bursts[a:b] += 0.4 * np.sin(2 * np.pi * 3000 * local) * np.hanning(b - a)
    signal = (tone + bursts).astype(np.float32)
    source = tmp_path / "tone_bursts.wav"
    _write_stereo_wav(source, signal, signal)
    destination = tmp_path / "vocals.mp3"
    extract_vocals(source, destination)

    output = _decode_with_ffmpeg(destination).mean(axis=1)
    segment = slice(int(0.8 * sr), int(1.6 * sr))
    in_ratio = _tone_amplitude(signal, segment, 440.0) / float(np.max(np.abs(signal)))
    out_ratio = _tone_amplitude(output, segment, 440.0) / float(np.max(np.abs(output)))
    assert 20.0 * np.log10(out_ratio / in_ratio) > -6.0


@requires_ffmpeg
def test_extract_vocals_does_not_dull_harmonic_voice(tmp_path: Path) -> None:
    """Presence and air bands must not lose energy relative to the low-mids."""
    sr = 44100
    t = np.arange(sr * 2) / sr
    voice = np.zeros(t.size)
    for harmonic in range(1, 41):
        voice += np.sin(2 * np.pi * harmonic * 150.0 * t + 0.13 * harmonic) / harmonic**0.7
    voice *= 0.25 / float(np.max(np.abs(voice)))
    source = tmp_path / "harmonics.wav"
    _write_stereo_wav(source, voice, voice)
    destination = tmp_path / "vocals.mp3"
    extract_vocals(source, destination)

    output = _decode_with_ffmpeg(destination).mean(axis=1)

    def ratio_db(signal: np.ndarray, low: float, high: float) -> float:
        power = np.abs(np.fft.rfft(signal * np.hanning(signal.size))) ** 2
        freqs = np.fft.rfftfreq(signal.size, 1.0 / sr)
        mid = power[(freqs >= 300.0) & (freqs < 800.0)].sum()
        band = power[(freqs >= low) & (freqs < high)].sum()
        return float(10.0 * np.log10((band + 1e-20) / (mid + 1e-20)))

    assert ratio_db(output, 2500.0, 5000.0) >= ratio_db(voice, 2500.0, 5000.0)
    assert ratio_db(output, 5000.0, 8000.0) >= ratio_db(voice, 5000.0, 8000.0)


def test_estimate_f0_tracks_pure_tone_without_short_lag_bias() -> None:
    from app import separator

    sr = separator.SR
    t = np.arange(sr * 2) / sr
    mono = (0.3 * np.sin(2 * np.pi * 440.0 * t + 0.3)).astype(np.float32)
    window = np.hanning(separator.N_FFT + 1)[:-1].astype(np.float32)
    frames = separator._stft(mono, window).shape[1]
    f0, confidence = separator._estimate_f0(mono, frames)
    inner = f0[4:-4]
    assert float(np.median(inner)) == pytest.approx(440.0, rel=0.01)
    assert float(np.max(np.abs(inner - 440.0))) < 4.0
    assert float(np.median(confidence[4:-4])) < 0.1


def test_soft_comb_keeps_floor_between_harmonics() -> None:
    from app import separator

    freqs = separator._frequencies()
    bins = freqs[:, 0]
    f0 = np.float32(bins[np.argmin(np.abs(bins - 193.8))])
    mask = np.ones((bins.size, 32), dtype=np.float32)
    separator._apply_harmonic_comb(mask, np.full(32, f0, np.float32), np.zeros(32, np.float32), freqs)
    harmonic_bin = int(np.argmin(np.abs(bins - 2.0 * f0)))
    # a bin halfway between the 2nd and 3rd harmonics
    between_bin = int(np.argmin(np.abs(bins - 2.5 * f0)))
    assert float(mask[harmonic_bin].min()) > 0.99
    assert 0.5 <= float(mask[between_bin].max()) <= 0.68
    assert float(mask.min()) >= 0.39

    bypass = np.ones((bins.size, 32), dtype=np.float32)
    separator._apply_harmonic_comb(bypass, np.full(32, f0, np.float32), np.full(32, 0.6, np.float32), freqs)
    assert float(bypass.min()) > 0.999


@requires_ffmpeg
def test_extract_vocals_normalizes_quiet_signal(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr * 2) / sr
    quiet = 0.03 * np.sin(2 * np.pi * 440 * t)
    source = tmp_path / "source.wav"
    _write_stereo_wav(source, quiet, quiet)
    destination = tmp_path / "vocals.mp3"
    extract_vocals(source, destination)

    output = _decode_with_ffmpeg(destination)
    peak = float(np.max(np.abs(output)))
    assert 0.6 < peak <= 1.0


@requires_ffmpeg
def test_extract_vocals_reports_decode_errors(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"not audio" * 50)
    with pytest.raises(SeparationError):
        extract_vocals(broken, tmp_path / "vocals.mp3")
