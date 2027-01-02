"""Unit tests for the unified framing correction editor and exporter."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from prompt_video_editor.framing_editor import (
    Project,
    build_arg_parser,
    center_at,
    edit_point,
    expression,
    probe,
    region,
)


def _mock_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Project:
    src = tmp_path / "input.mp4"
    base = tmp_path / "smooth_vertical_fixed.mp4"
    src.write_bytes(b"source-video")
    base.write_bytes(b"base-video")

    def fake_probe(path: Path):
        if path == src:
            return (1920, 1080, Fraction(30, 1), 300)
        return (1080, 1920, Fraction(30, 1), 300)

    monkeypatch.setattr("prompt_video_editor.framing_editor.probe", fake_probe)
    return Project(source=src, base=base, use_preset=False)


def test_center_at_expression_and_edit_point() -> None:
    pts = [[10, 400], [30, 800]]
    assert center_at(pts, 10) == pytest.approx(400.0)
    assert center_at(pts, 20) == pytest.approx(600.0)
    assert center_at(pts, 30) == pytest.approx(800.0)

    expr = expression(pts)
    assert expr.startswith("400+(400)*")

    updated = edit_point(pts, start=10, frame=20, x=550)
    assert updated == [[10, 400], [20, 550], [30, 800]]
    assert edit_point(pts, start=10, frame=20, x=550, hold=True) == [[10, 550]]


def test_project_validation_save_and_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = _mock_project(tmp_path, monkeypatch)
    assert proj.cw == 608
    assert proj.limit(0) == 304
    assert proj.limit(9999) == 1920 - 304

    valid_rows = [[10, 50, [[10, 500], [40, 800]]]]
    proj.save(valid_rows)
    assert proj.file.is_file()

    graph = proj.graph()
    assert "between(n,10,49)" in graph
    assert "overlay=enable=" in graph

    with pytest.raises(ValueError):
        proj.check([[10, 50, [[10, 500]]], [40, 80, [[40, 600]]]])
    with pytest.raises(ValueError):
        proj.check([[10, 50, [[10, 100]]]])


def test_project_render_uses_filter_complex_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj = _mock_project(tmp_path, monkeypatch)
    proj.save([[10, 50, [[10, 600]]]])
    dest = proj.output_name()
    assert dest.name == "smooth_vertical_repaired.mp4"

    commands: list[list[str]] = []

    def fake_run(args: list[str]) -> bytes:
        commands.append(args)
        assert "-filter_complex_script" in args
        assert "-/filter_complex" not in args
        part_path = Path(args[-1])
        part_path.write_bytes(b"rendered")
        return b""

    monkeypatch.setattr("prompt_video_editor.framing_editor.run", fake_run)
    monkeypatch.setattr(
        "prompt_video_editor.framing_editor.probe",
        lambda path: (1920, 1080, Fraction(30, 1), 300)
        if path == proj.source
        else (1080, 1920, Fraction(30, 1), 300),
    )

    out = proj.render(dest)
    assert out == dest
    assert dest.is_file()
    assert len(commands) == 1


def test_framing_editor_cli_args() -> None:
    args = build_arg_parser().parse_args(
        ["--source", "wide.mp4", "--base", "vert.mp4", "--output", "out.mp4", "--export", "--no-preset"]
    )
    assert args.source == "wide.mp4"
    assert args.base == "vert.mp4"
    assert args.output == "out.mp4"
    assert args.export is True
    assert args.no_preset is True


def test_region_and_fractional_fps_ntsc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "ntsc_in.mp4"
    base = tmp_path / "ntsc_vert.mp4"
    src.write_bytes(b"src")
    base.write_bytes(b"base")

    rate = Fraction(24000, 1001)
    monkeypatch.setattr(
        "prompt_video_editor.framing_editor.probe",
        lambda path: (1920, 1080, rate, 240) if path == src else (1080, 1920, rate, 240),
    )
    proj = Project(source=src, base=base, use_preset=False)
    i, j = region(proj, 1.0, 2.5)
    assert 0 <= i < j <= proj.count

    proj.save([[i, j, [[i, 600], [j - 1, 800]]]])
    graph = proj.graph()
    assert "round(t*24000/1001)" in graph

    for bad_a, bad_b in ((-0.1, 1.0), (2.0, 2.0), (3.0, 1.0), (0.0, 99.0), (1.0, 1.0001)):
        with pytest.raises(ValueError):
            region(proj, bad_a, bad_b)


def test_probe_rejects_zero_frames_or_invalid_rate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "bad.mp4"
    clip.write_bytes(b"x")

    monkeypatch.setattr(
        "prompt_video_editor.framing_editor.run",
        lambda _args: b'{"streams": [{"width": 1920, "height": 1080, "avg_frame_rate": "0/1", "nb_frames": "10"}]}',
    )
    with pytest.raises(ValueError, match="Invalid frame rate"):
        probe(clip)

    monkeypatch.setattr(
        "prompt_video_editor.framing_editor.run",
        lambda _args: b'{"streams": [{"width": 1920, "height": 1080, "avg_frame_rate": "30/1", "nb_frames": "0"}]}',
    )
    with pytest.raises(ValueError, match="No video frames"):
        probe(clip)
