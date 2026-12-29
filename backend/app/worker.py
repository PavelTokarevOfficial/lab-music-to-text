from __future__ import annotations

import logging
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Protocol

from . import audio_utils, config, db
from .separator import MdxOnnxEngine

logger = logging.getLogger(__name__)


class VocalEngine(Protocol):
    def separate(self, source: Path, destination: Path) -> float: ...


class NeuralVocalEngine:
    """Runs the MDX-Net ONNX extractor (model is loaded lazily on first track)."""

    def __init__(self) -> None:
        self._engine = MdxOnnxEngine()

    def set_progress_callback(self, callback: Any) -> None:
        self._engine.set_progress_callback(callback)

    def separate(self, source: Path, destination: Path) -> float:
        return self._engine.separate(source, destination)


class VocalWorker:
    """Single background worker processing the FIFO queue of uploaded tracks."""

    def __init__(self, engine: VocalEngine | None = None) -> None:
        self.engine: VocalEngine = engine or NeuralVocalEngine()
        self._queue: deque[str] = deque()
        self._queued: set[str] = set()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.current_track_id: str | None = None
        self._progress: dict[str, dict[str, Any]] = {}

    # ----------------------------------------------------------- queue API
    def enqueue(self, track_id: str) -> None:
        with self._lock:
            if track_id in self._queued or track_id == self.current_track_id:
                return
            self._queue.append(track_id)
            self._queued.add(track_id)
        self._wake.set()

    def recover(self) -> None:
        for track_id in db.reset_inflight_jobs():
            self.enqueue(track_id)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def start(self) -> None:
        if self._thread is not None:
            return
        self.recover()
        self._thread = threading.Thread(target=self._run, name="vocal-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    # ------------------------------------------------------------ progress
    def _update_progress(self, track_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._progress[track_id] = {
                "stage": str(payload.get("stage") or "processing"),
                "percent": max(0, min(100, int(payload.get("percent") or 0))),
                "message": str(payload.get("message") or ""),
            }

    def get_progress(self, track_id: str) -> dict[str, Any] | None:
        with self._lock:
            progress = self._progress.get(track_id)
            return dict(progress) if progress is not None else None

    def clear_progress(self, track_id: str) -> None:
        with self._lock:
            self._progress.pop(track_id, None)

    # -------------------------------------------------------------- worker
    def _next(self) -> str | None:
        with self._lock:
            if not self._queue:
                self.current_track_id = None
                return None
            track_id = self._queue.popleft()
            self._queued.discard(track_id)
            self.current_track_id = track_id
            return track_id

    def _run(self) -> None:
        while not self._stop.is_set():
            track_id = self._next()
            if track_id is None:
                self._wake.wait(timeout=0.5)
                self._wake.clear()
                continue
            try:
                self._process(track_id)
            except Exception:  # pragma: no cover - defensive, _process handles its own errors
                logger.exception("Unexpected worker failure for track=%s", track_id)
            finally:
                with self._lock:
                    self.current_track_id = None

    def _process(self, track_id: str) -> None:
        track = db.get_track(track_id)
        if track is None:
            return
        if not db.mark_processing(track_id):
            return
        folder = config.TRACKS_DIR / track_id
        destination = folder / "vocals.mp3"
        source = config.DATA_DIR / track["source_file"]
        logger.info("Job started: track=%s title=%s", track_id, track["title"])
        started = time.perf_counter()
        setter = getattr(self.engine, "set_progress_callback", None)
        if callable(setter):
            setter(lambda payload: self._update_progress(track_id, payload))
        self._update_progress(track_id, {"stage": "model", "percent": 0, "message": "Подготовка…"})
        try:
            try:
                elapsed = float(self.engine.separate(source, destination))
            except Exception as exc:
                destination.unlink(missing_ok=True)
                error = audio_utils.format_error(exc)
                db.mark_error(track_id, error)
                logger.warning("Job failed: track=%s error=%s", track_id, error)
                return

            if db.get_track(track_id) is None:
                # Track was deleted while the worker was busy.
                shutil.rmtree(folder, ignore_errors=True)
                logger.info("Job discarded (track deleted): track=%s", track_id)
                return

            if not destination.is_file():
                error = "Обработчик не создал файл вокала"
                db.mark_error(track_id, error)
                logger.warning("Job failed: track=%s error=%s", track_id, error)
                return

            size_bytes = destination.stat().st_size
            if db.mark_ready(
                track_id,
                elapsed_sec=elapsed,
                output_file=f"tracks/{track_id}/vocals.mp3",
                size_bytes=size_bytes,
            ):
                logger.info(
                    "Job finished: track=%s elapsed=%.3fs total=%.3fs size=%d",
                    track_id,
                    elapsed,
                    time.perf_counter() - started,
                    size_bytes,
                )
        finally:
            if callable(setter):
                setter(None)
            self.clear_progress(track_id)


def describe_engine() -> dict[str, Any]:
    return {"name": "onnx-mdxnet", "device": "CPU", "algorithm": "UVR-MDX-NET-Voc_FT (ONNX Runtime, CPU)"}
