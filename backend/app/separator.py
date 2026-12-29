"""Vocal extraction with the lightweight MDX-Net ONNX model.

Model: **UVR-MDX-NET-Voc_FT** (MDX-Net, 64 MB, single vocals stem), run with
ONNX Runtime on CPU. No PyTorch, no GPU. Inference follows the original UVR /
python-audio-separator pipeline:

1. Decode the track with ffmpeg to 44.1 kHz stereo float32.
2. Peak-normalise the mix to 0.9, split it into ~5.9 s chunks with a tiny
   overlap, and compute a centre-padded Hann STFT (n_fft=7680, hop=1024,
   3072 frequency bins, 256 frames per chunk).
3. Run the ONNX model on each chunk: input ``(1, 4, 3072, 256)`` with real /
   imaginary parts for both channels; the first three bins are zeroed.
4. Inverse STFT, overlap-add with a Hann window and divide by the window
   envelope. Restore the input peak, normalise the result to 0.92 and encode
   MP3 44.1 kHz stereo 192 kbit/s with ffmpeg.

The weights are not shipped in git or the image. On the first run they are
downloaded into the data volume (``/app/data/models``) and checked by SHA-256.
"""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import config

logger = logging.getLogger(__name__)

SR = 44100
N_FFT = 7680
HOP = 1024
DIM_F = 3072
DIM_T = 256
N_BINS = N_FFT // 2 + 1
TRIM = N_FFT // 2
CHUNK_SIZE = HOP * (DIM_T - 1)  # 261120 samples, ~5.9 s
GEN_SIZE = CHUNK_SIZE - 2 * TRIM
ZEROED_BINS = 3

# 0.25 (the python-audio-separator default) needs 6 chunks for 20 s and 55 for
# 4 min; 0.02 still gives a smooth crossfade but only 4 and 42 chunks, and the
# quality on the 5-track stand is identical (18.83 vs 18.80 dB SNR on mardy).
OVERLAP = 0.02
INPUT_NORMALIZATION_PEAK = 0.9
TARGET_PEAK = 0.92
OUTPUT_BITRATE = "192k"

MODEL_FILENAME = "UVR-MDX-NET-Voc_FT.onnx"
MODEL_URL = (
    "https://github.com/TRvlvr/model_repo/releases/download/"
    "all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx"
)
MODEL_SHA256 = "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111"
MODEL_SIZE_BYTES = 66_762_490

ALGORITHM_INFO = {
    "id": "mdxnet_voc_ft_onnx",
    "name": "MDX-Net Voc_FT (нейросеть, ONNX Runtime)",
    "summary": (
        "Лёгкая модель UVR-MDX-NET-Voc_FT (64 МБ) на ONNX Runtime, только CPU: "
        "без PyTorch и GPU. Веса скачиваются в volume при первом запуске."
    ),
}

_VERIFY_LOCK = threading.Lock()
_SESSION_LOCK = threading.Lock()
_VERIFIED: set[tuple[str, int, int]] = set()
_SESSION_CACHE: dict[tuple[str, int, int, int], Any] = {}


class SeparationError(Exception):
    """Raised when the model, ffmpeg or the separation pipeline fails."""


# --------------------------------------------------------------------------- model file
def default_model_path() -> Path:
    override = os.getenv("LAB_MDX_MODEL_PATH")
    if override:
        return Path(override).expanduser().resolve()
    return config.MODELS_DIR / MODEL_FILENAME


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_model(path: Path | None = None) -> Path:
    """Return a verified model file, downloading it into the data volume if needed."""
    target = (path or default_model_path()).resolve()
    if target.is_file():
        stat = target.stat()
        key = (str(target), stat.st_size, stat.st_mtime_ns)
        if stat.st_size == MODEL_SIZE_BYTES:
            with _VERIFY_LOCK:
                verified = key in _VERIFIED
            if verified:
                return target
            if _sha256_file(target) == MODEL_SHA256:
                with _VERIFY_LOCK:
                    _VERIFIED.add(key)
                return target
        logger.warning("Model file %s has an unexpected size or checksum; re-downloading", target)

    with _VERIFY_LOCK:
        # Another thread might have finished the download while we waited.
        if target.is_file() and target.stat().st_size == MODEL_SIZE_BYTES:
            key = (str(target), target.stat().st_size, target.stat().st_mtime_ns)
            if key in _VERIFIED:
                return target

        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        url = os.getenv("LAB_MDX_MODEL_URL", MODEL_URL)
        logger.info("Downloading model %s -> %s", url, target)
        started = time.perf_counter()
        digest = hashlib.sha256()
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "vocal-lab/0.1"})
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as sink:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    sink.write(block)
                    digest.update(block)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            raise SeparationError(
                f"Не удалось скачать модель {MODEL_FILENAME} ({type(exc).__name__}: {exc}). "
                f"Положите файл вручную в {target} или задайте LAB_MDX_MODEL_PATH."
            ) from exc

        size = partial.stat().st_size
        checksum = digest.hexdigest()
        if size != MODEL_SIZE_BYTES or checksum != MODEL_SHA256:
            partial.unlink(missing_ok=True)
            raise SeparationError(
                f"Скачанная модель {MODEL_FILENAME} повреждена: размер {size} Б, "
                f"SHA-256 {checksum[:16]}… (ожидалось {MODEL_SIZE_BYTES} Б, {MODEL_SHA256[:16]}…)."
            )
        partial.replace(target)
        stat = target.stat()
        _VERIFIED.add((str(target), stat.st_size, stat.st_mtime_ns))
        logger.info("Model ready: %s (%.1f MB, %.1fs)", target, size / 1e6, time.perf_counter() - started)
        return target


def _model_threads() -> int:
    raw = os.getenv("LAB_MDX_THREADS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            logger.warning("Ignoring invalid LAB_MDX_THREADS=%r", raw)
    return os.cpu_count() or 4


def _load_session(model_file: Path):
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - depends on the image
        raise SeparationError("onnxruntime не установлен в окружении") from exc

    stat = model_file.stat()
    threads = _model_threads()
    key = (str(model_file), stat.st_size, stat.st_mtime_ns, threads)
    with _SESSION_LOCK:
        session = _SESSION_CACHE.get(key)
        if session is not None:
            return session

        started = time.perf_counter()
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        # The arena keeps ~2 GB of activations for this model; without it the
        # peak is ~1.3 GB and inference is slightly faster on the ARM stand.
        options.enable_cpu_mem_arena = False
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        try:
            session = ort.InferenceSession(
                str(model_file), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise SeparationError(
                f"Не удалось загрузить модель {model_file.name}: {type(exc).__name__}: {exc}"
            ) from exc
        _SESSION_CACHE.clear()
        _SESSION_CACHE[key] = session
        logger.info("Model loaded: %s (onnxruntime %s, threads=%d, %.2fs)", model_file.name, ort.__version__, threads, time.perf_counter() - started)
        return session


# --------------------------------------------------------------------------- audio io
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
            result = subprocess.run(command, stdout=raw_file, stderr=subprocess.PIPE, timeout=300)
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
    return samples.reshape(-1, 2).T.copy()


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


# --------------------------------------------------------------------------- STFT / ISTFT
def _window() -> np.ndarray:
    """Periodic Hann window matching ``torch.hann_window(..., periodic=True)``."""
    n = np.arange(N_FFT, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / N_FFT)).astype(np.float32)


def _stft_chunk(chunk: np.ndarray, window: np.ndarray) -> np.ndarray:
    """``(2, CHUNK_SIZE)`` -> model input ``(1, 4, DIM_F, DIM_T)``."""
    padded = np.pad(chunk, ((0, 0), (TRIM, TRIM)), mode="reflect")
    frames = sliding_window_view(padded, N_FFT, axis=1)[:, ::HOP, :]
    spectrum = np.fft.rfft(frames.astype(np.float32) * window, n=N_FFT, axis=-1)[:, :, :DIM_F]
    model_input = np.empty((1, 4, DIM_F, spectrum.shape[1]), dtype=np.float32)
    for channel in range(2):
        model_input[0, 2 * channel] = spectrum[channel].real.T
        model_input[0, 2 * channel + 1] = spectrum[channel].imag.T
    model_input[0, :, :ZEROED_BINS, :] = 0.0
    return model_input


def _envelope(frames_count: int, window: np.ndarray) -> np.ndarray:
    total = N_FFT + HOP * (frames_count - 1)
    envelope = np.zeros(total, dtype=np.float32)
    window_sq = window * window
    for index in range(frames_count):
        start = index * HOP
        envelope[start : start + N_FFT] += window_sq
    return np.maximum(envelope, 1e-11, out=envelope)


def _istft_chunk(prediction: np.ndarray, window: np.ndarray, envelope: np.ndarray) -> np.ndarray:
    """``(1, 4, DIM_F, DIM_T)`` -> stereo ``(2, CHUNK_SIZE)``."""
    prediction = prediction[0]
    frames_count = prediction.shape[2]
    spectrum = np.zeros((2, frames_count, N_BINS), dtype=np.complex64)
    for channel in range(2):
        real = prediction[2 * channel]
        imag = prediction[2 * channel + 1]
        spectrum[channel, :, :DIM_F] = (real + 1j * imag).T
    blocks = np.fft.irfft(spectrum, n=N_FFT, axis=-1).astype(np.float32)
    blocks *= window
    total = N_FFT + HOP * (frames_count - 1)
    output = np.zeros((2, total), dtype=np.float32)
    for index in range(frames_count):
        start = index * HOP
        output[:, start : start + N_FFT] += blocks[:, index]
    output /= envelope
    return output[:, TRIM : TRIM + CHUNK_SIZE]


# --------------------------------------------------------------------------- separation
def _demix(
    mix: np.ndarray,
    session: Any,
    window: np.ndarray,
    envelope: np.ndarray,
    overlap: float = OVERLAP,
    on_chunk: Callable[[int, int], None] | None = None,
    on_chunk_done: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Run all chunks of one track. ``mix`` is ``(2, samples)`` float32."""
    length = mix.shape[1]
    # Same padding rule as python-audio-separator's MDXSeparator.demix.
    pad = GEN_SIZE + TRIM - (length % GEN_SIZE)
    mixture = np.concatenate(
        (
            np.zeros((2, TRIM), dtype=np.float32),
            mix,
            np.zeros((2, pad), dtype=np.float32),
        ),
        axis=1,
    )
    step = max(1, int(round((1.0 - overlap) * CHUNK_SIZE)))
    total_chunks = (mixture.shape[1] + step - 1) // step

    result = np.zeros((2, mixture.shape[1]), dtype=np.float32)
    divider = np.zeros((2, mixture.shape[1]), dtype=np.float32)
    started = time.perf_counter()
    for chunk_index, start in enumerate(range(0, mixture.shape[1], step), start=1):
        if on_chunk is not None:
            on_chunk(chunk_index, total_chunks)
        end = min(start + CHUNK_SIZE, mixture.shape[1])
        actual = end - start
        fade = np.hanning(actual).astype(np.float32)
        part = mixture[:, start:end]
        if actual != CHUNK_SIZE:
            part = np.concatenate(
                (part, np.zeros((2, CHUNK_SIZE - actual), dtype=np.float32)), axis=1
            )
        model_input = _stft_chunk(np.ascontiguousarray(part), window)
        try:
            prediction = session.run(None, {"input": model_input})[0]
        except Exception as exc:
            raise SeparationError(
                f"Ошибка инференса MDX-Net на чанке {chunk_index}/{total_chunks}: {type(exc).__name__}: {exc}"
            ) from exc
        waves = _istft_chunk(prediction, window, envelope)
        waves[:, :actual] *= fade
        divider[:, start:end] += fade
        result[:, start:end] += waves[:, :actual]
        logger.info(
            "MDX chunk %d/%d done (%.1fs elapsed)",
            chunk_index,
            total_chunks,
            time.perf_counter() - started,
        )
        if on_chunk_done is not None:
            on_chunk_done(chunk_index, total_chunks)

    source = result / np.maximum(divider, 1e-8)
    return source[:, TRIM : TRIM + length]


class MdxOnnxEngine:
    """Separates one track with UVR-MDX-NET-Voc_FT via ONNX Runtime."""

    def __init__(
        self,
        model_path: Path | None = None,
        overlap: float = OVERLAP,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.model_path = model_path
        self.overlap = overlap
        self._progress_callback = progress

    def set_progress_callback(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        self._progress_callback = callback

    def _report(self, stage: str, percent: int, message: str) -> None:
        callback = self._progress_callback
        if callback is None:
            return
        try:
            callback({"stage": stage, "percent": max(0, min(100, int(percent))), "message": message})
        except Exception:  # pragma: no cover - progress must never break extraction
            logger.debug("Progress callback failed", exc_info=True)

    def separate(self, source: Path, destination: Path) -> float:
        started = time.perf_counter()
        self._report("model", 0, "Готовим модель…")
        model_file = ensure_model(self.model_path)
        session = _load_session(model_file)
        prepared = time.perf_counter()
        self._report("decode", 2, "Декодируем аудио…")

        mix = _decode_stereo(source)
        decoded = time.perf_counter()
        peak = float(np.abs(mix).max())
        if peak > INPUT_NORMALIZATION_PEAK:
            mix = mix * (INPUT_NORMALIZATION_PEAK / peak)

        window = _window()
        envelope = _envelope(DIM_T, window)

        def on_chunk(chunk_index: int, total_chunks: int) -> None:
            percent = 5 + round(90 * (chunk_index - 1) / max(1, total_chunks))
            self._report("inference", percent, f"Анализ: чанк {chunk_index}/{total_chunks}")

        def on_chunk_done(chunk_index: int, total_chunks: int) -> None:
            percent = 5 + round(90 * chunk_index / max(1, total_chunks))
            self._report("inference", percent, f"Готово: чанк {chunk_index}/{total_chunks}")

        self._report("inference", 5, "Запускаем анализ…")
        predicted = _demix(
            mix,
            session,
            window,
            envelope,
            overlap=self.overlap,
            on_chunk=on_chunk,
            on_chunk_done=on_chunk_done,
        ) * peak
        inferred = time.perf_counter()
        self._report("encode", 97, "Кодируем MP3…")

        out_peak = float(np.abs(predicted).max())
        if out_peak > 0:
            predicted = predicted * (TARGET_PEAK / out_peak)
        _encode_mp3(destination, predicted)
        finished = time.perf_counter()
        self._report("done", 100, "Готово")
        logger.info(
            "MDX separated %.1fs audio: model %.2fs, decode %.2fs, inference %.2fs, encode %.2fs, total %.2fs",
            mix.shape[1] / SR,
            prepared - started,
            decoded - prepared,
            inferred - decoded,
            finished - inferred,
            finished - started,
        )
        return finished - started


_DEFAULT_ENGINE = MdxOnnxEngine()


def extract_vocals(source: Path, destination: Path) -> float:
    """Extract vocals from ``source`` into ``destination`` MP3; return elapsed seconds."""
    return _DEFAULT_ENGINE.separate(source, destination)
