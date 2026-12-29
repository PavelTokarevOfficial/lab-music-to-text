from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest

from app import audio_utils, config
from app.main import _clean_filename, _content_disposition, _parse_range
from app import separator
from app.separator import SeparationError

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


# ----------------------------------------------------------------- MDX-Net ONNX extractor
def test_stft_istft_roundtrip() -> None:
    sr = separator.SR
    t = np.arange(separator.CHUNK_SIZE) / sr
    left = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 3000 * t)
    right = 0.25 * np.sin(2 * np.pi * 440 * t + 0.2) + 0.15 * np.sin(2 * np.pi * 12000 * t)
    chunk = np.stack([left, right]).astype(np.float32)

    window = separator._window()
    envelope = separator._envelope(separator.DIM_T, window)
    model_input = separator._stft_chunk(chunk, window)

    assert model_input.shape == (1, 4, separator.DIM_F, separator.DIM_T)
    assert model_input.dtype == np.float32
    assert np.all(model_input[0, :, :3, :] == 0)

    restored = separator._istft_chunk(model_input, window, envelope)
    assert restored.shape == chunk.shape
    # The model keeps 3072 of 3841 bins, so the very edges of a chunk ring a
    # little after reflection padding; the interior must reconstruct cleanly.
    interior = slice(4096, -4096)
    assert float(np.max(np.abs(restored[:, interior] - chunk[:, interior]))) < 1e-3


def test_model_constants_describe_uvr_mdxnet_voc_ft() -> None:
    assert separator.MODEL_FILENAME == "UVR-MDX-NET-Voc_FT.onnx"
    assert separator.MODEL_SIZE_BYTES == 66_762_490
    assert len(separator.MODEL_SHA256) == 64
    assert separator.MODEL_URL.endswith("/UVR-MDX-NET-Voc_FT.onnx")
    assert separator.DIM_T == 256
    assert separator.CHUNK_SIZE == separator.HOP * (separator.DIM_T - 1)


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def test_ensure_model_downloads_verifies_and_reuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"fake model weights " * 200
    digest = hashlib.sha256(payload).hexdigest()
    calls: list[str] = []

    def fake_urlopen(request, timeout=60):
        calls.append(request.full_url)
        return _FakeResponse(payload)

    monkeypatch.setattr(separator, "MODEL_SIZE_BYTES", len(payload))
    monkeypatch.setattr(separator, "MODEL_SHA256", digest)
    monkeypatch.setattr(separator, "MODEL_URL", "https://example.test/model.onnx")
    monkeypatch.setattr(separator.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(separator, "_VERIFIED", set())

    target = tmp_path / "models" / separator.MODEL_FILENAME
    assert separator.ensure_model(target) == target.resolve()
    assert target.read_bytes() == payload
    assert not target.with_name(target.name + ".part").exists()
    assert calls == ["https://example.test/model.onnx"]

    # Second call trusts the cached checksum and does not download again.
    assert separator.ensure_model(target) == target.resolve()
    assert len(calls) == 1


def test_ensure_model_rejects_corrupted_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"not the real weights"
    monkeypatch.setattr(separator, "MODEL_SIZE_BYTES", len(payload))
    monkeypatch.setattr(separator, "MODEL_SHA256", "0" * 64)
    monkeypatch.setattr(separator.urllib.request, "urlopen", lambda request, timeout=60: _FakeResponse(payload))
    monkeypatch.setattr(separator, "_VERIFIED", set())

    target = tmp_path / "models" / separator.MODEL_FILENAME
    with pytest.raises(SeparationError, match="повреждена"):
        separator.ensure_model(target)
    assert not target.exists()
    assert not target.with_name(target.name + ".part").exists()


@requires_ffmpeg
def _decode_with_ffmpeg(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", "44100", "pipe:1"],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)


@requires_ffmpeg
def test_decode_stereo_returns_stereo_float32(tmp_path: Path) -> None:
    import wave

    sr = 8000
    t = np.arange(sr) / sr
    mono = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    source = tmp_path / "tone.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(mono.tobytes())
    audio = separator._decode_stereo(source)
    assert audio.shape == (2, separator.SR)
    assert audio.dtype == np.float32
    assert np.allclose(audio[0], audio[1], atol=1e-5)
    assert float(np.max(np.abs(audio))) > 0.2


@requires_ffmpeg
def test_decode_stereo_reports_broken_audio(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"not audio" * 50)
    with pytest.raises(SeparationError):
        separator._decode_stereo(broken)


@requires_ffmpeg
def test_encode_mp3_writes_stereo_192k(tmp_path: Path) -> None:
    sr = separator.SR
    t = np.arange(sr) / sr
    tone = 0.3 * np.sin(2 * np.pi * 440 * t)
    audio = np.stack([tone, 0.7 * tone]).astype(np.float32)
    destination = tmp_path / "vocals.mp3"

    separator._encode_mp3(destination, audio)

    assert destination.is_file() and destination.stat().st_size > 5000
    output = _decode_with_ffmpeg(destination)
    assert output.shape == (pytest.approx(sr, abs=3000), 2)
    probe = audio_utils.probe_audio(destination)
    assert probe.codec == "mp3"
    assert probe.sample_rate == 44100
    assert probe.channels == 2
    assert probe.bitrate and 150_000 < probe.bitrate < 230_000


@requires_ffmpeg
@pytest.mark.skipif(
    not os.getenv("LAB_TEST_MDX_MODEL"),
    reason="set LAB_TEST_MDX_MODEL=/path/to/UVR-MDX-NET-Voc_FT.onnx for the slow neural check",
)
def test_mdx_engine_separates_real_audio(tmp_path: Path) -> None:
    import wave

    sr = 44100
    t = np.arange(sr * 2) / sr
    tone = 0.3 * np.sin(2 * np.pi * 440 * t)
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        pcm = (np.stack([tone, tone], axis=1) * 32767).astype("<i2")
        wav.writeframes(pcm.tobytes())
    destination = tmp_path / "vocals.mp3"

    engine = separator.MdxOnnxEngine(model_path=Path(os.environ["LAB_TEST_MDX_MODEL"]))
    elapsed = engine.separate(source, destination)

    assert elapsed > 0
    assert destination.is_file() and destination.stat().st_size > 1000
    output = _decode_with_ffmpeg(destination)
    assert output.shape[0] == pytest.approx(2 * sr, abs=4000)
