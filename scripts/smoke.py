#!/usr/bin/env python3
"""End-to-end smoke test for a running Vocal Lab instance.

Usage:
    python3 scripts/smoke.py path/to/track.flac [more.flac ...]
    LAB_URL=http://127.0.0.1:8000 python3 scripts/smoke.py track.mp3

Only the Python standard library is required, so the script works with any
Python 3.9+ interpreter on the host. It uploads all given files in one request
like the web UI does, waits until vocal extraction reaches a terminal state for
every track and prints timings and speed factors.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TERMINAL = {"ready", "error"}

# Keep progress lines visible when stdout is redirected to a file or CI log.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def request(base: str, path: str, *, method: str = "GET", data: bytes | None = None, headers: dict[str, str] | None = None):
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            raw = response.read()
            return response.status, dict(response.headers), raw
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def get_json(base: str, path: str):
    status, _headers, raw = request(base, path)
    payload = json.loads(raw.decode("utf-8")) if raw else None
    if status >= 400:
        raise RuntimeError(f"GET {path} -> HTTP {status}: {payload}")
    return payload


def multipart_body(files: list[Path]) -> tuple[bytes, str]:
    boundary = f"----vocal-lab-{secrets.token_hex(12)}"
    chunks: list[bytes] = []
    for file in files:
        content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="files"; filename="{file.name}"\r\n'.encode("utf-8")
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode())
        chunks.append(file.read_bytes())
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def fmt_seconds(value: float | None) -> str:
    if value is None:
        return "—"
    if value < 60:
        return f"{value:.1f} с"
    return f"{int(value // 60)}:{int(value % 60):02d}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the Vocal Lab API")
    parser.add_argument("files", nargs="+", type=Path, help="audio files to upload")
    parser.add_argument("--base", default=os.environ.get("LAB_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for all jobs")
    args = parser.parse_args()

    missing = [str(path) for path in args.files if not path.is_file()]
    if missing:
        print("Files not found: " + ", ".join(missing), file=sys.stderr)
        return 2

    base = args.base.rstrip("/")
    print(f"→ {base}")
    health = get_json(base, "/api/health")
    print(f"  API {health['version']} · engine {health['engine']['name']} ({health['engine']['device']})")
    print(f"  algorithm: {health['algorithm']['name']} — {health['algorithm']['summary']}")

    body, content_type = multipart_body(list(args.files))
    status, _headers, raw = request(
        base,
        "/api/tracks",
        method="POST",
        data=body,
        headers={"Content-Type": content_type, "Content-Length": str(len(body))},
    )
    payload = json.loads(raw.decode("utf-8")) if raw else {}
    if status != 201:
        print(f"Upload failed: HTTP {status}: {payload}", file=sys.stderr)
        return 1
    for error in payload.get("errors", []):
        print(f"  ! {error['filename']}: {error['error']}", file=sys.stderr)

    tracks = payload.get("tracks", [])
    if not tracks:
        print("No tracks were accepted.", file=sys.stderr)
        return 1

    ids = [track["id"] for track in tracks]
    print(f"\nUploaded {len(ids)} track(s). Waiting for vocal extraction...\n")
    started = time.time()
    last_line = ""
    details: dict[str, dict] = {}
    while time.time() - started < args.timeout:
        pending = 0
        states: list[str] = []
        for track_id in ids:
            try:
                detail = get_json(base, f"/api/tracks/{track_id}")
            except RuntimeError as exc:
                print(f"  ! {exc}", file=sys.stderr)
                continue
            details[track_id] = detail
            state = detail["vocal"]["status"]
            if state not in TERMINAL:
                pending += 1
                label = "обработка" if state == "processing" else "в очереди"
                states.append(f"{detail['title'][:24]}: {label}")
        line = " | ".join(states[:4])
        if line != last_line:
            if line:
                print(f"[{int(time.time() - started):>4}s] {line}")
            last_line = line
        if pending == 0:
            break
        time.sleep(0.2)
    else:
        print(f"Timed out after {args.timeout:.0f}s; some jobs are still running.", file=sys.stderr)

    print("\nResults")
    print("=" * 78)
    failures = 0
    for track_id in ids:
        detail = details.get(track_id)
        if detail is None:
            failures += 1
            continue
        print(f"{detail['title']}  ({detail['duration_sec']:.1f} с, {detail['original_filename']})")
        vocal = detail["vocal"]
        if vocal["status"] == "ready":
            elapsed = vocal["elapsed_sec"] or 0.0
            speed = detail["duration_sec"] / elapsed if elapsed > 0 else 0.0
            print(
                f"  ✓ вокал  {fmt_seconds(elapsed):>8}  ×{speed:.2f} реального времени  "
                f"MP3 {vocal['size_bytes'] / 1024 / 1024:.1f} МБ"
            )
        elif vocal["status"] == "error":
            failures += 1
            print(f"  ✗ ошибка: {vocal['error']}")
        else:
            failures += 1
            print(f"  … {vocal['status']}")
        print()
    if failures:
        print(f"Done with {failures} problem(s).")
        return 1
    print("All extractions finished successfully.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
