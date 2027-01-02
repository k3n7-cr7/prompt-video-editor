"""Unit tests for silence detection interval math and FFmpeg integration."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from prompt_video_editor.media import VideoInfo
from prompt_video_editor.silence import (
    build_silence_filter_graph,
    compute_keep_segments,
    remove_silence,
)


def test_compute_keep_segments_with_padding() -> None:
    keep = compute_keep_segments([1.0, 5.0], [2.0, 6.0], total_duration=10.0, padding=0.10)
    expected = [(0.0, 1.1), (1.9, 5.1), (5.9, 10.0)]
    assert len(keep) == len(expected)
    for got, want in zip(keep, expected):
        assert got == pytest.approx(want)


def test_compute_keep_segments_trailing_unclosed_silence() -> None:
    keep = compute_keep_segments([4.0], [], total_duration=6.0, padding=0.10)
    assert len(keep) == 1
    assert keep[0] == pytest.approx((0.0, 4.1))


def test_compute_keep_segments_entire_clip_silent() -> None:
    keep = compute_keep_segments([0.0], [5.0], total_duration=5.0, padding=0.0)
    assert keep == []


def test_build_silence_filter_graph() -> None:
    graph = build_silence_filter_graph([(0.0, 1.5), (3.0, 4.5)])
    assert "[0:v]trim=start=0.000000:end=1.500000,setpts=PTS-STARTPTS[v0]" in graph
    assert "[0:a]atrim=start=3.000000:end=4.500000,asetpts=PTS-STARTPTS[a1]" in graph
    assert graph.endswith("[v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa]")


def test_remove_silence_skips_when_no_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "silent_video.mp4"
    src.write_bytes(b"fake")

    monkeypatch.setattr("prompt_video_editor.silence.ensure_binary", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "prompt_video_editor.silence.probe_video_info",
        lambda _path: VideoInfo(width=1920, height=1080, duration=5.0, has_audio=False),
    )

    result = remove_silence(src, tmp_path / "out.mp4")
    assert result == src


def test_remove_silence_skips_reencode_when_no_silence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "talking.mp4"
    src.write_bytes(b"fake")

    monkeypatch.setattr("prompt_video_editor.silence.ensure_binary", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "prompt_video_editor.silence.probe_video_info",
        lambda _path: VideoInfo(width=1920, height=1080, duration=5.0, has_audio=True),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )

    result = remove_silence(src, tmp_path / "out.mp4")
    assert result == src


def test_remove_silence_runs_ffmpeg_with_filter_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "talking.mp4"
    dst = tmp_path / "clean.mp4"
    src.write_bytes(b"fake")

    monkeypatch.setattr("prompt_video_editor.silence.ensure_binary", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "prompt_video_editor.silence.probe_video_info",
        lambda _path: VideoInfo(width=1920, height=1080, duration=5.0, has_audio=True),
    )

    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        if "-af" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="",
                stderr="silence_start: 1.0\nsilence_end: 2.0\n",
            )
        script_idx = cmd.index("-filter_complex_script") + 1
        script_contents = Path(cmd[script_idx]).read_text(encoding="utf-8")
        assert "concat=n=2:v=1:a=1" in script_contents
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = remove_silence(src, dst)
    assert result == dst
    assert len(calls) == 2


def test_compute_keep_segments_clamps_out_of_range_values() -> None:
    keep = compute_keep_segments([-1.0, 4.0], [1.0, 99.0], total_duration=5.0, padding=0.10)
    assert len(keep) == 1
    assert keep[0] == pytest.approx((0.9, 4.1))


@pytest.mark.parametrize(
    ("noise_db", "min_duration", "padding"),
    [
        (0.0, 0.3, 0.1),
        (5.0, 0.3, 0.1),
        (-25.0, 0.0, 0.1),
        (-25.0, -0.5, 0.1),
        (-25.0, 0.3, -0.1),
    ],
)
def test_remove_silence_rejects_invalid_params(
    tmp_path: Path,
    noise_db: float,
    min_duration: float,
    padding: float,
) -> None:
    with pytest.raises(ValueError):
        remove_silence(
            tmp_path / "in.mp4",
            tmp_path / "out.mp4",
            noise_db=noise_db,
            min_duration=min_duration,
            padding=padding,
        )


def test_remove_silence_surfaces_ffmpeg_stderr_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "talking.mp4"
    src.write_bytes(b"fake")

    monkeypatch.setattr("prompt_video_editor.silence.ensure_binary", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "prompt_video_editor.silence.probe_video_info",
        lambda _path: VideoInfo(width=1920, height=1080, duration=5.0, has_audio=True),
    )

    def fake_run(cmd, **_kwargs):
        if "-af" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="", stderr="silence_start: 1.0\nsilence_end: 2.0\n"
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="codec explosion")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="codec explosion"):
        remove_silence(src, tmp_path / "out.mp4")
