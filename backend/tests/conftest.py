from __future__ import annotations

import io
import math
import struct
import sys
import time
import wave
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import config, db, main  # noqa: E402
from app.worker import VocalWorker  # noqa: E402


def make_wav_bytes(
    seconds: float = 1.0,
    sample_rate: int = 8000,
    frequency: float = 220.0,
    channels: int = 1,
    stereo: tuple[float, float] | None = None,
) -> bytes:
    """A small but real PCM WAV with a modulated tone."""
    frames = int(seconds * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        samples = bytearray()
        for index in range(frames):
            t = index / sample_rate
            envelope = 0.25 + 0.75 * abs(math.sin(2 * math.pi * 1.5 * t))
            if stereo is not None:
                left = int(16000 * envelope * stereo[0] * math.sin(2 * math.pi * frequency * t))
                right = int(16000 * envelope * stereo[1] * math.sin(2 * math.pi * frequency * t))
                samples.extend(struct.pack("<hh", left, right))
            else:
                value = int(16000 * envelope * math.sin(2 * math.pi * frequency * t))
                samples.extend(struct.pack("<h", value))
        wav.writeframes(bytes(samples))
    return buffer.getvalue()


WAV_BYTES = make_wav_bytes()


class FakeEngine:
    """Stands in for the DSP extractor; records calls and can fail on demand."""

    def __init__(self) -> None:
        self.fail = False
        self.calls: list[str] = []
        self.delay = 0.0
        self.output_bytes = WAV_BYTES
        self.progress_callback = None

    def set_progress_callback(self, callback) -> None:
        self.progress_callback = callback

    def separate(self, source: Path, destination: Path) -> float:
        self.calls.append(source.parent.name)
        if callable(self.progress_callback):
            self.progress_callback(
                {"stage": "inference", "percent": 42, "message": "Анализ: чанк 1/2"}
            )
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("fake separation failure")
        destination.write_bytes(self.output_bytes)
        return 0.123


class Lab:
    def __init__(self, client: TestClient, engine: FakeEngine) -> None:
        self.client = client
        self.engine = engine


@pytest.fixture
def make_lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    def _make(engine: FakeEngine | None = None) -> Any:
        data_dir = tmp_path / "data"
        monkeypatch.setattr(config, "DATA_DIR", data_dir)
        monkeypatch.setattr(config, "TRACKS_DIR", data_dir / "tracks")
        monkeypatch.setattr(config, "DB_PATH", data_dir / "lab-v2.sqlite3")
        monkeypatch.setattr(config, "MAX_UPLOAD_MB", 5)
        monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 5 * 1024 * 1024)
        monkeypatch.setattr(config, "MAX_FILES_PER_REQUEST", 5)

        fake_engine = engine or FakeEngine()

        def worker_factory() -> VocalWorker:
            return VocalWorker(engine=fake_engine)

        monkeypatch.setattr(main, "VocalWorker", worker_factory)
        client = TestClient(main.app)
        client.__enter__()
        return Lab(client, fake_engine)

    created: list[Lab] = []

    def factory(engine: FakeEngine | None = None) -> Lab:
        lab = _make(engine)
        created.append(lab)
        return lab

    yield factory

    for lab in created:
        lab.client.__exit__(None, None, None)


def upload_wav(client: TestClient, name: str = "tone.wav", payload: bytes | None = None):
    return client.post(
        "/api/tracks",
        files={"files": (name, WAV_BYTES if payload is None else payload, "audio/wav")},
    )


def wait_for_track(
    client: TestClient,
    track_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    timeout: float = 10.0,
) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] | None = None
    while time.time() < deadline:
        response = client.get(f"/api/tracks/{track_id}")
        if response.status_code == 200:
            last = response.json()
            if predicate(last):
                return last
        time.sleep(0.03)
    raise AssertionError(f"Track {track_id} did not reach the expected state in {timeout}s; last={last}")


__all__ = [
    "FakeEngine",
    "Lab",
    "WAV_BYTES",
    "db",
    "make_wav_bytes",
    "upload_wav",
    "wait_for_track",
]
