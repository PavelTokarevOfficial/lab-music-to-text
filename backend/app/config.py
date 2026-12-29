from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BASE_DIR.parent


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw).expanduser().resolve() if raw else default


DATA_DIR = _env_path("LAB_DATA_DIR", REPO_DIR / "data")
TRACKS_DIR = DATA_DIR / "tracks"
MODELS_DIR = _env_path("LAB_MODELS_DIR", DATA_DIR / "models")
DB_PATH = DATA_DIR / "lab-v2.sqlite3"
STATIC_DIR = _env_path("LAB_STATIC_DIR", REPO_DIR / "static")

MAX_UPLOAD_MB = int(os.getenv("LAB_MAX_UPLOAD_MB", "200"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_FILES_PER_REQUEST = int(os.getenv("LAB_MAX_FILES_PER_REQUEST", "20"))

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("LAB_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]

# All accepted upload extensions (lower-case, including the dot).
ALLOWED_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
    ".oga",
    ".opus",
    ".aiff",
    ".aif",
    ".wma",
}

# Formats a browser can play back directly from <audio>.
BROWSER_PLAYABLE_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".oga", ".opus"}

MIME_TYPES = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".aac": "audio/mp4",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".wma": "audio/x-ms-wma",
}


def ensure_directories() -> None:
    for directory in (DATA_DIR, TRACKS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
