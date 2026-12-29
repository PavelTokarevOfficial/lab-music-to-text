from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from . import config


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(config.DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db() -> None:
    config.ensure_directories()
    with _connect() as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS tracks (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                source_file TEXT NOT NULL,
                source_mime TEXT NOT NULL,
                playback_file TEXT NOT NULL,
                playback_mime TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                duration_sec REAL NOT NULL,
                sample_rate INTEGER,
                channels INTEGER,
                bitrate INTEGER,
                codec TEXT,
                format_name TEXT,
                artist TEXT,
                album TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vocals (
                track_id TEXT PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
                status TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'ready', 'error')),
                error TEXT,
                elapsed_sec REAL,
                output_file TEXT,
                size_bytes INTEGER,
                started_at TEXT,
                finished_at TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_vocals_status ON vocals(status);
            CREATE INDEX IF NOT EXISTS idx_tracks_created_at ON tracks(created_at);
            """
        )


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def create_track(track: dict[str, Any]) -> None:
    now = now_iso()
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO tracks (
                id, title, original_filename, source_file, source_mime,
                playback_file, playback_mime, size_bytes, duration_sec,
                sample_rate, channels, bitrate, codec, format_name, artist, album,
                created_at
            ) VALUES (
                :id, :title, :original_filename, :source_file, :source_mime,
                :playback_file, :playback_mime, :size_bytes, :duration_sec,
                :sample_rate, :channels, :bitrate, :codec, :format_name, :artist, :album,
                :created_at
            )
            """,
            {**track, "created_at": now},
        )
        connection.execute(
            "INSERT INTO vocals (track_id, status, updated_at) VALUES (?, 'queued', ?)",
            (track["id"], now),
        )


def get_track(track_id: str) -> dict[str, Any] | None:
    with _connect() as connection:
        row = connection.execute("SELECT * FROM tracks WHERE id = ?", (track_id,)).fetchone()
    return _row_to_dict(row)


def list_tracks() -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute("SELECT * FROM tracks ORDER BY created_at DESC, id DESC").fetchall()
    return [dict(row) for row in rows]


def delete_track(track_id: str) -> bool:
    with _connect() as connection:
        cursor = connection.execute("DELETE FROM tracks WHERE id = ?", (track_id,))
        return cursor.rowcount > 0


def get_vocal(track_id: str) -> dict[str, Any] | None:
    with _connect() as connection:
        row = connection.execute("SELECT * FROM vocals WHERE track_id = ?", (track_id,)).fetchone()
    return _row_to_dict(row)


def list_vocals() -> dict[str, dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute("SELECT * FROM vocals").fetchall()
    return {row["track_id"]: dict(row) for row in rows}


def mark_processing(track_id: str) -> bool:
    now = now_iso()
    with _connect() as connection:
        cursor = connection.execute(
            """
            UPDATE vocals
               SET status = 'processing',
                   error = NULL,
                   elapsed_sec = NULL,
                   output_file = NULL,
                   size_bytes = NULL,
                   started_at = ?,
                   finished_at = NULL,
                   updated_at = ?
             WHERE track_id = ? AND status = 'queued'
            """,
            (now, now, track_id),
        )
        return cursor.rowcount > 0


def mark_ready(track_id: str, *, elapsed_sec: float, output_file: str, size_bytes: int) -> bool:
    now = now_iso()
    with _connect() as connection:
        cursor = connection.execute(
            """
            UPDATE vocals
               SET status = 'ready',
                   error = NULL,
                   elapsed_sec = ?,
                   output_file = ?,
                   size_bytes = ?,
                   finished_at = ?,
                   updated_at = ?
             WHERE track_id = ? AND status = 'processing'
            """,
            (round(elapsed_sec, 4), output_file, size_bytes, now, now, track_id),
        )
        return cursor.rowcount > 0


def mark_error(track_id: str, error: str) -> bool:
    now = now_iso()
    with _connect() as connection:
        cursor = connection.execute(
            """
            UPDATE vocals
               SET status = 'error',
                   error = ?,
                   finished_at = ?,
                   updated_at = ?
             WHERE track_id = ? AND status = 'processing'
            """,
            (error[:1200], now, now, track_id),
        )
        return cursor.rowcount > 0


def requeue(track_id: str) -> bool:
    now = now_iso()
    with _connect() as connection:
        cursor = connection.execute(
            """
            UPDATE vocals
               SET status = 'queued',
                   error = NULL,
                   elapsed_sec = NULL,
                   output_file = NULL,
                   size_bytes = NULL,
                   started_at = NULL,
                   finished_at = NULL,
                   updated_at = ?
             WHERE track_id = ? AND status = 'error'
            """,
            (now, track_id),
        )
        return cursor.rowcount > 0


def reset_inflight_jobs() -> list[str]:
    """Recover jobs interrupted by a restart and return queued track ids in FIFO order."""
    now = now_iso()
    with _connect() as connection:
        connection.execute(
            """
            UPDATE vocals
               SET status = 'queued',
                   started_at = NULL,
                   updated_at = ?
             WHERE status = 'processing'
            """,
            (now,),
        )
        rows = connection.execute(
            """
            SELECT v.track_id
              FROM vocals v
              JOIN tracks t ON t.id = v.track_id
             WHERE v.status = 'queued'
             ORDER BY t.created_at ASC, t.id ASC
            """
        ).fetchall()
    return [row["track_id"] for row in rows]
