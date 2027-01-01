"""Unit tests for pipeline orchestration and CLI flags."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from prompt_video_editor.cli import main as cli_main
from prompt_video_editor.media import VideoInfo
from prompt_video_editor.parser import EditSettings
from prompt_video_editor.pipeline import (
    PipelineOptions,
    build_cinematic_filters,
    build_ffmpeg_command,
    build_video_filters,
    build_zoom_filter,
    resolve_target_dimensions,
    run_pipeline,
)


def test_resolve_target_dimensions() -> None:
    landscape = VideoInfo(width=1920, height=1080, duration=10.0, has_audio=True)
    assert resolve_target_dimensions("original", landscape) == (1920, 1080)
    assert resolve_target_dimensions("9:16", landscape) == (1080, 1920)
    assert resolve_target_dimensions("1:1", landscape) == (1080, 1080)
    assert resolve_target_dimensions("16:9", landscape) == (1920, 1080)


def test_build_video_filters_with_zoom_cinematic_and_already_framed(tmp_path: Path) -> None:
    ass_path = tmp_path / "dir:with spaces" / "animated.ass"
    filters = build_video_filters(
        "9:16",
        ass_path=ass_path,
        already_framed=True,
        zoom=True,
        style="cinematic",
        target_width=1080,
        target_height=1920,
        fps=30.0,
    )
    assert not any(f.startswith("scale=") for f in filters)
    assert build_zoom_filter(1080, 1920, 30.0) in filters
    for cinematic_filter in build_cinematic_filters():
        assert cinematic_filter in filters
    assert filters[-1].startswith("ass='")
    assert "\\:" in filters[-1]

    cmd = build_ffmpeg_command(
        source_path=tmp_path / "in.mp4",
        output_path=tmp_path / "out.mp4",
        filters=filters,
        duration=15,
        has_audio=False,
    )
    assert "-t" in cmd and "15" in cmd
    assert "-an" in cmd
    assert "-c:a" not in cmd


def test_run_pipeline_uses_smart_reframe_for_vertical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "clip.mp4"
    dst = tmp_path / "out.mp4"
    src.write_bytes(b"fake")

    monkeypatch.setattr("prompt_video_editor.pipeline.ensure_binary", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "prompt_video_editor.pipeline.probe_video_info",
        lambda path: VideoInfo(width=1920, height=1080, duration=12.0, has_audio=True, fps=30.0)
        if path == src
        else VideoInfo(width=1080, height=1920, duration=12.0, has_audio=True, fps=30.0),
    )

    reframe_calls: list[tuple[str, tuple[int, int] | None]] = []

    def fake_reframe(**kwargs):
        reframe_calls.append((kwargs["aspect_ratio"], kwargs["output_size"]))
        out = Path(kwargs["output_path"])
        out.write_bytes(b"reframed")
        return out

    monkeypatch.setattr("prompt_video_editor.pipeline.reframe_video", fake_reframe)
    monkeypatch.setattr(
        "prompt_video_editor.pipeline.generate_subtitles",
        lambda **kwargs: Path(kwargs["output_ass_path"]),
    )

    ffmpeg_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        ffmpeg_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    settings = EditSettings(aspect_ratio="9:16", subtitles=True, zoom=True, style="cinematic")
    result = run_pipeline(src, dst, settings, PipelineOptions(fast_crop=False))
    assert result == dst
    assert reframe_calls == [("9:16", (1080, 1920))]
    vf_arg = ffmpeg_cmds[0][ffmpeg_cmds[0].index("-vf") + 1]
    assert "crop=1080:1920" not in vf_arg
    assert "zoompan=" in vf_arg
    assert "vignette=" in vf_arg


def test_run_pipeline_fast_crop_skips_smart_reframe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "clip.mp4"
    dst = tmp_path / "out.mp4"
    src.write_bytes(b"fake")

    monkeypatch.setattr("prompt_video_editor.pipeline.ensure_binary", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "prompt_video_editor.pipeline.probe_video_info",
        lambda _path: VideoInfo(width=1920, height=1080, duration=12.0, has_audio=True),
    )

    def fail_reframe(**_kwargs):
        raise AssertionError("smart reframe should not run when fast_crop=True")

    monkeypatch.setattr("prompt_video_editor.pipeline.reframe_video", fail_reframe)

    ffmpeg_cmds: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: ffmpeg_cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0),
    )

    settings = EditSettings(aspect_ratio="1:1", subtitles=False)
    run_pipeline(src, dst, settings, PipelineOptions(fast_crop=True))
    vf_arg = ffmpeg_cmds[0][ffmpeg_cmds[0].index("-vf") + 1]
    assert "scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080,setsar=1" in vf_arg


def test_run_pipeline_original_aspect_uses_probed_dimensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "clip.mp4"
    dst = tmp_path / "out.mp4"
    src.write_bytes(b"fake")

    monkeypatch.setattr("prompt_video_editor.pipeline.ensure_binary", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "prompt_video_editor.pipeline.probe_video_info",
        lambda _path: VideoInfo(width=1920, height=1080, duration=12.0, has_audio=True),
    )

    recorded_dims: list[tuple[int, int]] = []

    def fake_subtitles(**kwargs):
        recorded_dims.append((kwargs["width"], kwargs["height"]))
        ass_file = Path(kwargs["output_ass_path"])
        ass_file.write_text("[Script Info]\n", encoding="utf-8")
        return ass_file

    monkeypatch.setattr("prompt_video_editor.pipeline.generate_subtitles", fake_subtitles)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0),
    )

    settings = EditSettings(aspect_ratio="original", subtitles=True)
    result = run_pipeline(src, dst, settings, PipelineOptions())
    assert result == dst
    assert recorded_dims == [(1920, 1080)]


def test_cli_dry_run_outputs_settings(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "prompt_video_editor.cli.parse_instruction",
        lambda instruction, model: EditSettings(duration=20, aspect_ratio="9:16"),
    )

    exit_code = cli_main(["--prompt", "20s vertical reel", "--dry-run", "--fast-crop"])
    assert exit_code == 0
    captured = capsys.readouterr()
    json_start = captured.out.index("{")
    parsed = json.loads(captured.out[json_start:])
    assert parsed["duration"] == 20
    assert parsed["aspect_ratio"] == "9:16"


def test_cli_preset_and_settings_json_bypass_ollama(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_ollama(*_args, **_kwargs):
        raise AssertionError("Ollama should not be called with --preset or --settings-json")

    monkeypatch.setattr("prompt_video_editor.cli.parse_instruction", fail_ollama)

    assert cli_main(["--preset", "shorts", "--dry-run"]) == 0
    out_preset = capsys.readouterr().out
    parsed_preset = json.loads(out_preset[out_preset.index("{") :])
    assert parsed_preset["duration"] == 60
    assert parsed_preset["zoom"] is True

    assert (
        cli_main(
            [
                "--settings-json",
                '{"aspect_ratio": "1:1", "style": "cinematic"}',
                "--subtitle-position",
                "top",
                "--language",
                "en",
                "--reframe-mode",
                "fast",
                "--dry-run",
            ]
        )
        == 0
    )
    out_json = capsys.readouterr().out
    parsed_json = json.loads(out_json[out_json.index("{") :])
    assert parsed_json["aspect_ratio"] == "1:1"
    assert parsed_json["style"] == "cinematic"
