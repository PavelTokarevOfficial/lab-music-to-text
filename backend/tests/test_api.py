from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from app import config, db
from app.worker import VocalWorker

from conftest import FakeEngine, Lab, WAV_BYTES, make_wav_bytes, upload_wav, wait_for_track


def wait_ready(client, track_id: str) -> dict[str, Any]:
    return wait_for_track(client, track_id, lambda track: track["vocal"]["status"] in {"ready", "error"})


# ----------------------------------------------------------------- health
def test_health_reports_mdxnet_engine(make_lab) -> None:
    lab = make_lab()
    payload = lab.client.get("/api/health").json()
    assert payload["status"] == "ok"
    assert payload["engine"]["name"] == "onnx-mdxnet"
    assert payload["engine"]["algorithm"] == "UVR-MDX-NET-Voc_FT (ONNX Runtime, CPU)"
    assert payload["algorithm"]["id"] == "mdxnet_voc_ft_onnx"
    assert payload["worker"] == {"pending": 0, "processing": False}
    assert payload["limits"]["max_upload_mb"] == 5


def test_models_endpoint_is_gone(make_lab) -> None:
    lab = make_lab()
    assert lab.client.get("/api/models").status_code == 404


# ----------------------------------------------------------------- upload + process
def test_upload_extracts_vocal_and_lists_track(make_lab) -> None:
    lab = make_lab()
    response = upload_wav(lab.client, "My Song.wav")
    assert response.status_code == 201
    body = response.json()
    assert body["errors"] == []
    created = body["tracks"][0]
    track_id = created["id"]
    assert created["title"] == "My Song"
    assert created["original_filename"] == "My Song.wav"
    assert created["duration_sec"] == pytest.approx(1.0, abs=0.05)
    assert created["format"]["codec"] == "pcm_s16le"
    assert created["original"]["audio_url"] == f"/api/tracks/{track_id}/audio/original"

    detail = wait_ready(lab.client, track_id)
    assert detail["vocal"]["status"] == "ready", detail["vocal"]
    assert detail["vocal"]["elapsed_sec"] == pytest.approx(0.123, abs=0.001)
    assert detail["vocal"]["error"] is None
    assert detail["vocal"]["size_bytes"] == len(WAV_BYTES)
    assert detail["vocal"]["audio_url"] == f"/api/tracks/{track_id}/audio/vocal"
    assert detail["vocal"]["download_url"] == f"/api/tracks/{track_id}/audio/vocal?download=1"
    assert lab.engine.calls == [track_id]

    listing = lab.client.get("/api/tracks").json()
    assert listing["algorithm"]["id"] == "mdxnet_voc_ft_onnx"
    assert len(listing["tracks"]) == 1
    summary = listing["tracks"][0]
    assert summary["id"] == track_id
    assert summary["vocal"]["status"] == "ready"
    assert summary["vocal"]["elapsed_sec"] == pytest.approx(0.123, abs=0.001)
    assert "peaks" not in summary and "separations" not in summary


def test_upload_multiple_files_and_per_file_errors(make_lab) -> None:
    lab = make_lab()
    response = lab.client.post(
        "/api/tracks",
        files=[
            ("files", ("first.wav", WAV_BYTES, "audio/wav")),
            ("files", ("notes.txt", b"hello", "text/plain")),
            ("files", ("broken.mp3", b"not audio at all" * 20, "audio/mpeg")),
            ("files", ("second.wav", make_wav_bytes(seconds=0.5), "audio/wav")),
        ],
    )
    assert response.status_code == 201
    body = response.json()
    assert [track["title"] for track in body["tracks"]] == ["first", "second"]
    errors = {item["filename"]: item["error"] for item in body["errors"]}
    assert set(errors) == {"notes.txt", "broken.mp3"}
    assert "не поддерживается" in errors["notes.txt"]
    assert "распознал" in errors["broken.mp3"]
    assert str(config.TRACKS_DIR) not in errors["broken.mp3"]
    for track in body["tracks"]:
        assert wait_ready(lab.client, track["id"])["vocal"]["status"] == "ready"
    assert lab.client.get("/api/tracks").json()["tracks"][0]["title"] == "second"


def test_upload_rejects_empty_and_too_large_files(make_lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = make_lab()
    empty = upload_wav(lab.client, "empty.wav", b"")
    assert empty.status_code == 201 and empty.json()["tracks"] == []
    assert "пустой" in empty.json()["errors"][0]["error"]

    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 100)
    huge = upload_wav(lab.client, "huge.wav", WAV_BYTES)
    assert huge.status_code == 201 and huge.json()["tracks"] == []
    assert "больше допустимых" in huge.json()["errors"][0]["error"]
    assert lab.client.get("/api/tracks").json()["tracks"] == []


def test_worker_processes_tracks_in_fifo_order(make_lab) -> None:
    engine = FakeEngine()
    engine.delay = 0.08
    lab = make_lab(engine)
    first = upload_wav(lab.client, "first.wav").json()["tracks"][0]
    second = upload_wav(lab.client, "second.wav").json()["tracks"][0]
    for track in (first, second):
        assert wait_ready(lab.client, track["id"])["vocal"]["status"] == "ready"
    assert engine.calls == [first["id"], second["id"]]


def test_progress_is_reported_while_processing(make_lab) -> None:
    engine = FakeEngine()
    engine.delay = 0.4
    lab = make_lab(engine)
    track_id = upload_wav(lab.client).json()["tracks"][0]["id"]

    processing = wait_for_track(
        lab.client,
        track_id,
        lambda track: track["vocal"]["status"] == "processing" and bool(track["vocal"].get("progress")),
    )
    progress = processing["vocal"]["progress"]
    assert progress == {"stage": "inference", "percent": 42, "message": "Анализ: чанк 1/2"}
    summary = lab.client.get("/api/tracks").json()["tracks"][0]
    assert summary["vocal"]["progress"] == progress

    ready = wait_ready(lab.client, track_id)
    assert ready["vocal"]["progress"] is None


# ----------------------------------------------------------------- errors + retry
def test_error_is_saved_and_retry_requeues(make_lab) -> None:
    engine = FakeEngine()
    engine.fail = True
    lab = make_lab(engine)
    track_id = upload_wav(lab.client).json()["tracks"][0]["id"]

    failed = wait_ready(lab.client, track_id)
    assert failed["vocal"]["status"] == "error"
    assert "fake separation failure" in failed["vocal"]["error"]
    assert failed["vocal"]["audio_url"] is None
    assert lab.client.get(f"/api/tracks/{track_id}/audio/vocal").status_code == 404

    engine.fail = False
    retried = lab.client.post(f"/api/tracks/{track_id}/retry")
    assert retried.status_code == 200
    assert retried.json()["vocal"]["status"] in {"queued", "processing", "ready"}
    ready = wait_for_track(lab.client, track_id, lambda track: track["vocal"]["status"] == "ready")
    assert ready["vocal"]["error"] is None
    assert lab.client.get(f"/api/tracks/{track_id}/audio/vocal").status_code == 200

    assert lab.client.post(f"/api/tracks/{track_id}/retry").status_code == 409
    assert lab.client.post("/api/tracks/unknown/retry").status_code == 404


def test_delete_track_and_unknown_ids(make_lab) -> None:
    lab = make_lab()
    track_id = upload_wav(lab.client).json()["tracks"][0]["id"]
    assert wait_ready(lab.client, track_id)["vocal"]["status"] == "ready"

    response = lab.client.delete(f"/api/tracks/{track_id}")
    assert response.status_code == 204
    assert lab.client.get(f"/api/tracks/{track_id}").status_code == 404
    assert lab.client.get(f"/api/tracks/{track_id}/audio/original").status_code == 404
    assert lab.client.get(f"/api/tracks/{track_id}/audio/vocal").status_code == 404
    assert lab.client.delete(f"/api/tracks/{track_id}").status_code == 404
    assert lab.client.get("/api/tracks").json()["tracks"] == []
    assert not (config.TRACKS_DIR / track_id).exists()


def test_delete_track_while_processing_does_not_resurrect_it(make_lab) -> None:
    engine = FakeEngine()
    engine.delay = 0.4
    lab = make_lab(engine)
    track_id = upload_wav(lab.client).json()["tracks"][0]["id"]
    wait_for_track(lab.client, track_id, lambda track: track["vocal"]["status"] == "processing")

    assert lab.client.delete(f"/api/tracks/{track_id}").status_code == 204
    time.sleep(0.6)
    assert lab.client.get("/api/tracks").json()["tracks"] == []
    assert lab.client.get(f"/api/tracks/{track_id}").status_code == 404
    assert not (config.TRACKS_DIR / track_id).exists()


# ----------------------------------------------------------------- audio serving
def test_audio_range_head_and_download(make_lab) -> None:
    lab = make_lab()
    track_id = upload_wav(lab.client, "Мой трек.wav").json()["tracks"][0]["id"]
    assert wait_ready(lab.client, track_id)["vocal"]["status"] == "ready"
    original = f"/api/tracks/{track_id}/audio/original"
    vocal = f"/api/tracks/{track_id}/audio/vocal"

    head = lab.client.head(original)
    assert head.status_code == 200
    assert head.headers["accept-ranges"] == "bytes"
    assert head.headers["content-length"] == str(len(WAV_BYTES))
    assert head.content == b""

    partial = lab.client.get(original, headers={"Range": "bytes=100-199"})
    assert partial.status_code == 206
    assert partial.headers["content-range"] == f"bytes 100-199/{len(WAV_BYTES)}"
    assert partial.content == WAV_BYTES[100:200]

    assert lab.client.get(original, headers={"Range": "bytes=999999-"}).status_code == 416
    suffix = lab.client.get(original, headers={"Range": "bytes=-10"})
    assert suffix.status_code == 206 and suffix.content == WAV_BYTES[-10:]

    download = lab.client.get(f"{original}?download=1")
    assert download.status_code == 200
    assert download.content == WAV_BYTES
    disposition = download.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert "filename*=UTF-8''" in disposition

    vocal_download = lab.client.get(f"{vocal}?download=1")
    assert vocal_download.status_code == 200
    assert vocal_download.headers["content-type"] == "audio/mpeg"
    assert "attachment" in vocal_download.headers["content-disposition"]
    assert vocal_download.content == WAV_BYTES


def test_vocal_audio_404_until_ready(make_lab) -> None:
    engine = FakeEngine()
    engine.delay = 0.3
    lab = make_lab(engine)
    track_id = upload_wav(lab.client).json()["tracks"][0]["id"]
    wait_for_track(lab.client, track_id, lambda track: track["vocal"]["status"] == "processing")
    assert lab.client.get(f"/api/tracks/{track_id}/audio/vocal").status_code == 404
    assert wait_for_track(lab.client, track_id, lambda track: track["vocal"]["status"] == "ready")
    assert lab.client.get(f"/api/tracks/{track_id}/audio/vocal").status_code == 200
    assert lab.client.get("/api/tracks/unknown/audio/vocal").status_code == 404


# ----------------------------------------------------------------- recovery
def test_recover_requeues_processing_tracks_after_restart(make_lab) -> None:
    lab = make_lab()
    track_id = "recover01"
    folder = config.TRACKS_DIR / track_id
    folder.mkdir(parents=True)
    (folder / "source.wav").write_bytes(WAV_BYTES)
    db.create_track(
        {
            "id": track_id,
            "title": "after crash",
            "original_filename": "after_crash.wav",
            "source_file": f"tracks/{track_id}/source.wav",
            "source_mime": "audio/wav",
            "playback_file": f"tracks/{track_id}/source.wav",
            "playback_mime": "audio/wav",
            "size_bytes": len(WAV_BYTES),
            "duration_sec": 1.0,
            "sample_rate": 8000,
            "channels": 1,
            "bitrate": 128000,
            "codec": "pcm_s16le",
            "format_name": "wav",
            "artist": None,
            "album": None,
        }
    )
    assert db.mark_processing(track_id)

    engine = FakeEngine()
    worker = VocalWorker(engine=engine)
    worker.recover()
    assert worker.pending_count == 1
    worker.start()
    try:
        ready = wait_for_track(lab.client, track_id, lambda track: track["vocal"]["status"] == "ready")
        assert ready["vocal"]["elapsed_sec"] == pytest.approx(0.123, abs=0.001)
    finally:
        worker.stop()
    assert engine.calls == [track_id]


def test_db_delete_cascades_vocal_row(make_lab) -> None:
    lab = make_lab()
    track_id = upload_wav(lab.client).json()["tracks"][0]["id"]
    wait_ready(lab.client, track_id)
    assert db.get_vocal(track_id) is not None
    assert db.delete_track(track_id)
    assert db.get_vocal(track_id) is None
