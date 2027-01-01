"""Unit tests for the FastAPI Studio Web UI server."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prompt_video_editor.media import VideoInfo
from prompt_video_editor.parser import EditSettings
from prompt_video_editor.server import create_app


def test_index_and_health(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    assert "PromptCut" in res.text
    assert "timelineLanes" in res.text

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "reels" in body["options"]["presets"]
    assert "ffmpeg" in body["capabilities"]


def test_parse_preset_and_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    preset_res = client.post("/api/parse", json={"preset": "shorts"})
    assert preset_res.status_code == 200
    assert preset_res.json()["settings"]["duration"] == 60
    assert preset_res.json()["source"] == "preset:shorts"

    monkeypatch.setattr(
        "prompt_video_editor.server.parse_instruction",
        lambda prompt, model: EditSettings(aspect_ratio="1:1", zoom=True),
    )
    prompt_res = client.post("/api/parse", json={"prompt": "Square clip with zoom"})
    assert prompt_res.status_code == 200
    assert prompt_res.json()["settings"]["aspect_ratio"] == "1:1"
    assert prompt_res.json()["settings"]["zoom"] is True

    bad_res = client.post("/api/parse", json={})
    assert bad_res.status_code == 400


def test_upload_and_job_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    monkeypatch.setattr(
        "prompt_video_editor.server.probe_video_info",
        lambda _path: VideoInfo(width=1920, height=1080, duration=8.0, has_audio=True, fps=30.0),
    )

    upload_res = client.post(
        "/api/upload",
        files={"file": ("demo.mp4", b"fake-mp4-bytes", "video/mp4")},
    )
    assert upload_res.status_code == 200
    uploaded = upload_res.json()
    file_id = uploaded["file_id"]
    assert uploaded["metadata"]["width"] == 1920

    dl_source = client.get(f"/api/files/{file_id}")
    assert dl_source.status_code == 200
    assert dl_source.content == b"fake-mp4-bytes"

    def fake_run_pipeline(input_path, output_path, settings, options):
        print("Removing awkward pauses...")
        print("Rendering your video...")
        Path(output_path).write_bytes(b"rendered-mp4-bytes")
        print("AI video editing completed!")
        return Path(output_path)

    monkeypatch.setattr("prompt_video_editor.server.run_pipeline", fake_run_pipeline)

    job_res = client.post(
        "/api/jobs",
        json={
            "file_id": file_id,
            "settings": {"aspect_ratio": "9:16", "subtitles": True, "style": "cinematic"},
            "subtitle_position": "top",
            "reframe_mode": "fast",
        },
    )
    assert job_res.status_code == 200
    job_id = job_res.json()["job_id"]

    job_data = {}
    for _ in range(40):
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        job_data = poll.json()
        if job_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert job_data["status"] == "completed"
    assert job_data["output_url"] is not None

    out_res = client.get(job_data["output_url"])
    assert out_res.status_code == 200
    assert out_res.content == b"rendered-mp4-bytes"

    list_res = client.get("/api/jobs")
    assert list_res.status_code == 200
    assert len(list_res.json()["jobs"]) == 1
