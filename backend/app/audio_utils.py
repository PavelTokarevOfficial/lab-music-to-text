from __future__ import annotations

import json
import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config

logger = logging.getLogger(__name__)


class AudioError(Exception):
    """Raised when a file cannot be probed, decoded or converted."""


@dataclass(frozen=True)
class AudioProbe:
    duration_sec: float
    sample_rate: int | None
    channels: int | None
    bitrate: int | None
    codec: str | None
    format_name: str | None
    artist: str | None
    album: str | None


def _run(command: list[str], *, timeout: float | None = None, binary: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
        text=not binary,
    )


def probe_audio(path: Path) -> AudioProbe:
    """Read basic audio metadata using ffprobe. Raises AudioError for non-audio files."""
    try:
        result = _run(
            [
                "ffprobe",
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            timeout=30,
        )
    except FileNotFoundError as exc:  # pragma: no cover - depends on environment
        raise AudioError("ffprobe не установлен в окружении") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioError("ffprobe не успел прочитать файл") from exc

    if result.returncode != 0:
        details = (result.stderr or "").strip().splitlines()
        reason = details[-1] if details else "неизвестный формат"
        # Don't leak internal container paths (e.g. "/app/data/tracks/<id>/source.mp3: ...").
        prefix = f"{path}: "
        if reason.startswith(prefix):
            reason = reason[len(prefix):]
        raise AudioError(f"ffprobe не распознал аудиофайл ({reason[:180]})")

    try:
        payload: dict[str, Any] = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise AudioError("ffprobe вернул некорректный ответ") from exc

    streams = payload.get("streams") or []
    audio_stream = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    if audio_stream is None:
        raise AudioError("В файле нет аудиодорожки")

    fmt = payload.get("format") or {}
    duration_raw = fmt.get("duration") or audio_stream.get("duration")
    try:
        duration = float(duration_raw)
    except (TypeError, ValueError) as exc:
        raise AudioError("Не удалось определить длительность аудио") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise AudioError("Длительность аудио равна нулю или не определена")

    def _int(value: Any) -> int | None:
        try:
            parsed = int(float(value))
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    tags: dict[str, str] = {}
    for source in (audio_stream.get("tags") or {}, fmt.get("tags") or {}):
        for key, value in source.items():
            if isinstance(value, str) and value.strip():
                tags[str(key).lower()] = value.strip()

    format_name = (fmt.get("format_name") or "").split(",")[0] or None
    if format_name == "mov" and path.suffix.lower() == ".m4a":
        format_name = "m4a"

    return AudioProbe(
        duration_sec=round(duration, 3),
        sample_rate=_int(audio_stream.get("sample_rate")),
        channels=_int(audio_stream.get("channels")),
        bitrate=_int(fmt.get("bit_rate")) or _int(audio_stream.get("bit_rate")),
        codec=(audio_stream.get("codec_name") or None),
        format_name=format_name,
        artist=tags.get("artist") or tags.get("album_artist"),
        album=tags.get("album"),
    )


def prepare_playback(source: Path, ext: str, folder: Path) -> tuple[Path, str]:
    """Return a browser-playable file and its MIME type.

    Common formats are served as-is (no generational loss). Rare formats are
    transcoded to MP3 while the untouched source remains available for download.
    """
    if ext in config.BROWSER_PLAYABLE_EXTENSIONS:
        return source, config.MIME_TYPES[ext]

    target = folder / "playback.mp3"
    try:
        result = _run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(source),
                "-vn",
                "-map_metadata",
                "-1",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "256k",
                str(target),
            ],
            timeout=300,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioError("ffmpeg не успел преобразовать файл для прослушивания") from exc
    if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        details = (result.stderr or "").strip().splitlines()
        reason = details[-1] if details else "ошибка ffmpeg"
        raise AudioError(f"Не удалось подготовить аудио к воспроизведению ({reason[:180]})")
    return target, "audio/mpeg"


def format_error(exc: BaseException) -> str:
    message = f"{type(exc).__name__}: {exc}".replace("\n", " ").strip()
    return message[:800] if message else type(exc).__name__
