from __future__ import annotations

import json
import logging
import os
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, audio_utils, config, db
from .separator import ALGORITHM_INFO
from .worker import VocalWorker, describe_engine

logging.basicConfig(
    level=os.getenv("LAB_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("vocal_lab")

worker: VocalWorker | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global worker
    config.ensure_directories()
    db.init_db()
    worker = VocalWorker()
    worker.start()
    logger.info("Vocal Lab API %s started; data dir: %s", __version__, config.DATA_DIR)
    try:
        yield
    finally:
        if worker is not None:
            worker.stop()


app = FastAPI(
    title="Vocal Lab API",
    description="Выделение вокала лёгкой нейросетью MDX-Net Voc_FT через ONNX Runtime (CPU).",
    version=__version__,
    lifespan=lifespan,
)

if config.CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )


@app.middleware("http")
async def _no_cache_index(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-cache"
    return response


class UploadProblem(Exception):
    """A user-facing validation/storage problem for one uploaded file."""


# --------------------------------------------------------------------------- helpers
def _require_worker() -> VocalWorker:
    if worker is None:  # pragma: no cover - only outside the app lifespan
        raise HTTPException(status_code=503, detail="Обработчик ещё не запущен")
    return worker


def _api_track(track_id: str) -> dict[str, Any]:
    track = db.get_track(track_id)
    if track is None:
        raise HTTPException(status_code=404, detail="Трек не найден")
    return track


def _vocal_progress(track_id: str, row: dict[str, Any] | None) -> dict[str, Any] | None:
    if worker is None or row is None or row["status"] != "processing":
        return None
    return worker.get_progress(track_id)


def _vocal_summary(track_id: str, row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"status": "queued", "elapsed_sec": None, "error": None, "progress": None}
    return {
        "status": row["status"],
        "elapsed_sec": row["elapsed_sec"],
        "error": row["error"],
        "progress": _vocal_progress(track_id, row),
    }


def _serialize_track_summary(track: dict[str, Any], vocal: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "id": track["id"],
        "title": track["title"],
        "original_filename": track["original_filename"],
        "created_at": track["created_at"],
        "duration_sec": track["duration_sec"],
        "size_bytes": track["size_bytes"],
        "artist": track["artist"],
        "format_name": track["format_name"],
        "vocal": _vocal_summary(track["id"], vocal),
    }


def _serialize_track_detail(track: dict[str, Any], vocal: dict[str, Any] | None) -> dict[str, Any]:
    track_id = track["id"]
    ready = bool(vocal and vocal["status"] == "ready" and vocal.get("output_file"))
    vocal_payload: dict[str, Any] = {
        **_vocal_summary(track_id, vocal),
        "started_at": vocal.get("started_at") if vocal else None,
        "finished_at": vocal.get("finished_at") if vocal else None,
        "size_bytes": vocal.get("size_bytes") if vocal else None,
        "audio_url": f"/api/tracks/{track_id}/audio/vocal" if ready else None,
        "download_url": f"/api/tracks/{track_id}/audio/vocal?download=1" if ready else None,
    }
    return {
        "id": track_id,
        "title": track["title"],
        "original_filename": track["original_filename"],
        "created_at": track["created_at"],
        "duration_sec": track["duration_sec"],
        "size_bytes": track["size_bytes"],
        "artist": track["artist"],
        "format_name": track["format_name"],
        "format": {
            "codec": track["codec"],
            "sample_rate": track["sample_rate"],
            "channels": track["channels"],
            "bitrate": track["bitrate"],
            "format_name": track["format_name"],
            "artist": track["artist"],
            "album": track["album"],
        },
        "original": {
            "audio_url": f"/api/tracks/{track_id}/audio/original",
            "download_url": f"/api/tracks/{track_id}/audio/original?download=1",
            "mime": track["playback_mime"],
            "size_bytes": track["size_bytes"],
            "filename": track["original_filename"],
        },
        "vocal": vocal_payload,
    }


def _track_detail(track_id: str) -> dict[str, Any]:
    track = _api_track(track_id)
    return _serialize_track_detail(track, db.get_vocal(track_id))


def _resolve_data_file(relative_path: str) -> Path:
    data_root = config.DATA_DIR.resolve()
    candidate = (data_root / relative_path).resolve()
    if data_root not in candidate.parents and candidate != data_root:
        raise HTTPException(status_code=400, detail="Некорректный путь к файлу")
    return candidate


def _clean_filename(raw: str | None) -> str:
    name = (raw or "").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip().strip(".")
    if not name:
        return "track"
    if len(name) > 200:
        stem, dot, suffix = name.rpartition(".")
        if dot and len(suffix) <= 10:
            name = stem[: 200 - len(suffix) - 1] + "." + suffix
        else:
            name = name[:200]
    return name


def _finalize_upload(
    track_id: str,
    folder: Path,
    source: Path,
    filename: str,
    ext: str,
    size_bytes: int,
) -> None:
    """Blocking part of the upload: probe, playback prep and DB insert."""
    try:
        probe = audio_utils.probe_audio(source)
        playback_path, playback_mime = audio_utils.prepare_playback(source, ext, folder)
        title = Path(filename).stem.strip()[:120] or "Без названия"
        track = {
            "id": track_id,
            "title": title,
            "original_filename": filename,
            "source_file": source.relative_to(config.DATA_DIR).as_posix(),
            "source_mime": config.MIME_TYPES.get(ext, "application/octet-stream"),
            "playback_file": playback_path.relative_to(config.DATA_DIR).as_posix(),
            "playback_mime": playback_mime,
            "size_bytes": size_bytes,
            "duration_sec": probe.duration_sec,
            "sample_rate": probe.sample_rate,
            "channels": probe.channels,
            "bitrate": probe.bitrate,
            "codec": probe.codec,
            "format_name": probe.format_name,
            "artist": probe.artist,
            "album": probe.album,
        }
        db.create_track(track)
    except audio_utils.AudioError as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise UploadProblem(str(exc)) from exc
    except UploadProblem:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        logger.exception("Could not ingest upload %s", filename)
        raise UploadProblem(f"Не удалось сохранить трек: {audio_utils.format_error(exc)}") from exc


async def _ingest_upload(upload: UploadFile) -> dict[str, Any]:
    filename = _clean_filename(upload.filename)
    ext = Path(filename).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        supported = ", ".join(sorted(item.lstrip(".").upper() for item in config.ALLOWED_EXTENSIONS))
        raise UploadProblem(f"Формат {ext or 'без расширения'} не поддерживается. Доступны: {supported}.")
    if len(filename) <= len(ext) or not Path(filename).stem.strip():
        raise UploadProblem("У файла нет имени")

    track_id = uuid.uuid4().hex
    folder = config.TRACKS_DIR / track_id
    folder.mkdir(parents=True, exist_ok=False)
    source = folder / f"source{ext}"
    size_bytes = 0
    try:
        with source.open("wb") as destination:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > config.MAX_UPLOAD_BYTES:
                    raise UploadProblem(f"Файл больше допустимых {config.MAX_UPLOAD_MB} МБ")
                destination.write(chunk)
        if size_bytes == 0:
            raise UploadProblem("Файл пустой")
    except UploadProblem:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        logger.exception("Upload write failed for %s", filename)
        raise UploadProblem(f"Не удалось загрузить файл: {audio_utils.format_error(exc)}") from exc

    await run_in_threadpool(_finalize_upload, track_id, folder, source, filename, ext, size_bytes)
    _require_worker().enqueue(track_id)
    return _track_detail(track_id)


# --------------------------------------------------------------------------- routes
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "engine": {**describe_engine(), "version": __version__},
        "algorithm": ALGORITHM_INFO,
        "worker": {
            "pending": worker.pending_count if worker is not None else 0,
            "processing": bool(worker and worker.current_track_id),
        },
        "limits": {"max_upload_mb": config.MAX_UPLOAD_MB},
    }


@app.get("/api/tracks")
def list_tracks() -> dict[str, Any]:
    tracks = db.list_tracks()
    vocals = db.list_vocals()
    return {
        "tracks": [
            _serialize_track_summary(track, vocals.get(track["id"]))
            for track in tracks
        ],
        "algorithm": ALGORITHM_INFO,
    }


@app.post("/api/tracks", status_code=201)
async def upload_tracks(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    if len(files) > config.MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=f"За один раз можно загрузить не более {config.MAX_FILES_PER_REQUEST} файлов",
        )
    created: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for upload in files:
        display_name = _clean_filename(upload.filename)
        try:
            created.append(await _ingest_upload(upload))
        except UploadProblem as exc:
            errors.append({"filename": display_name, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Unexpected upload failure for %s", display_name)
            errors.append(
                {
                    "filename": display_name,
                    "error": f"Внутренняя ошибка загрузки: {audio_utils.format_error(exc)}",
                }
            )
        finally:
            await upload.close()
    return {"tracks": created, "errors": errors}


@app.get("/api/tracks/{track_id}")
def get_track(track_id: str) -> dict[str, Any]:
    return _track_detail(track_id)


@app.delete("/api/tracks/{track_id}", status_code=204)
def delete_track(track_id: str) -> Response:
    _api_track(track_id)
    db.delete_track(track_id)
    if worker is not None:
        worker.clear_progress(track_id)
    shutil.rmtree(config.TRACKS_DIR / track_id, ignore_errors=True)
    return Response(status_code=204)


@app.post("/api/tracks/{track_id}/retry")
def retry_track(track_id: str) -> dict[str, Any]:
    _api_track(track_id)
    vocal = db.get_vocal(track_id)
    if vocal is None or vocal["status"] != "error":
        raise HTTPException(status_code=409, detail="Перезапускать нечего: вокал уже готов или ещё обрабатывается")
    folder = config.TRACKS_DIR / track_id
    (folder / "vocals.mp3").unlink(missing_ok=True)
    (folder / "vocals.flac").unlink(missing_ok=True)
    if not db.requeue(track_id):
        raise HTTPException(status_code=409, detail="Перезапускать нечего")
    _require_worker().enqueue(track_id)
    return _track_detail(track_id)


# -------------------------------------------------------------------- audio serving
def _content_disposition(filename: str) -> str:
    ascii_name = filename.encode("ascii", "ignore").decode("ascii")
    ascii_name = re.sub(r'[\\/\r\n"]+', "_", ascii_name).strip() or "audio"
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename, safe='')}"


def _parse_range(header: str, size: int) -> tuple[int, int] | None:
    if size <= 0:
        return None
    value = header.strip()
    if not value.lower().startswith("bytes="):
        return None
    spec = value[6:].strip()
    if "," in spec:  # Multiple ranges are not needed for <audio>; honour the first one.
        spec = spec.split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_raw, end_raw = spec.split("-", 1)
    start_raw, end_raw = start_raw.strip(), end_raw.strip()
    try:
        if start_raw == "":
            if end_raw == "":
                return None
            suffix = int(end_raw)
            if suffix <= 0:
                return None
            start = max(0, size - suffix)
            end = size - 1
        else:
            start = int(start_raw)
            if start < 0 or start >= size:
                return None
            end = int(end_raw) if end_raw else size - 1
            if end < start:
                return None
            end = min(end, size - 1)
    except ValueError:
        return None
    return start, end


def _file_chunks(path: Path, start: int, end: int, chunk_size: int = 256 * 1024) -> Iterator[bytes]:
    remaining = end - start + 1
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            data = handle.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def _serve_audio(
    path: Path,
    media_type: str,
    request: Request,
    download_name: str | None = None,
) -> Response:
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Аудиофайл ещё не готов или был удалён")
    size = path.stat().st_size
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-store",
        "Content-Type": media_type,
    }
    if download_name:
        headers["Content-Disposition"] = _content_disposition(download_name)

    range_header = request.headers.get("range")
    if not range_header:
        headers["Content-Length"] = str(size)
        if request.method == "HEAD":
            return Response(status_code=200, headers=headers)
        return StreamingResponse(_file_chunks(path, 0, size - 1), status_code=200, headers=headers)

    parsed = _parse_range(range_header, size)
    if parsed is None:
        return Response(
            status_code=416,
            headers={"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"},
        )
    start, end = parsed
    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    headers["Content-Length"] = str(end - start + 1)
    if request.method == "HEAD":
        return Response(status_code=206, headers=headers)
    return StreamingResponse(_file_chunks(path, start, end), status_code=206, headers=headers)


@app.api_route("/api/tracks/{track_id}/audio/original", methods=["GET", "HEAD"])
def original_audio(track_id: str, request: Request, download: bool = False) -> Response:
    track = _api_track(track_id)
    if download:
        path = _resolve_data_file(track["source_file"])
        return _serve_audio(path, track["source_mime"], request, track["original_filename"])
    path = _resolve_data_file(track["playback_file"])
    return _serve_audio(path, track["playback_mime"], request)


@app.api_route("/api/tracks/{track_id}/audio/vocal", methods=["GET", "HEAD"])
def vocal_audio(track_id: str, request: Request, download: bool = False) -> Response:
    _api_track(track_id)
    vocal = db.get_vocal(track_id)
    if vocal is None or vocal["status"] != "ready" or not vocal.get("output_file"):
        raise HTTPException(status_code=404, detail="Вокал ещё не готов")
    path = _resolve_data_file(vocal["output_file"])
    is_flac = path.suffix.lower() == ".flac"
    media_type = "audio/flac" if is_flac else "audio/mpeg"
    if download:
        safe_stem = re.sub(r'[\\/\r\n"]+', "_", _api_track(track_id)["title"]).strip() or "track"
        extension = "flac" if is_flac else "mp3"
        return _serve_audio(path, media_type, request, f"{safe_stem}_vocals.{extension}")
    return _serve_audio(path, media_type, request)


# ------------------------------------------------------------------------- frontend
if (config.STATIC_DIR / "index.html").is_file():
    app.mount("/", StaticFiles(directory=str(config.STATIC_DIR), html=True), name="frontend")
else:

    @app.get("/", include_in_schema=False)
    def frontend_not_built() -> dict[str, str]:
        return {
            "service": "Vocal Lab API",
            "message": "Фронтенд не собран. Запустите `npm run dev` во frontend/ или соберите Docker-образ.",
            "docs": "/docs",
        }
