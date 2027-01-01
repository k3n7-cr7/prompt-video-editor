"""Unit tests for the unified smart reframing module."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from prompt_video_editor.reframe import (
    CropGeometry,
    assign_faces,
    compute_crop_geometry,
    dominant_track,
    median_filter,
    overlap,
    person_tracks,
    plan_shot,
    reframe_video,
    render_frame,
    select_torch_device,
    smooth_path,
)


def test_compute_crop_geometry_9_16_and_1_1() -> None:
    g_vert = compute_crop_geometry(1920, 1080, aspect_ratio="9:16")
    assert g_vert == CropGeometry(
        crop_width=603,
        crop_height=1072,
        output_width=1080,
        output_height=1920,
        y1=4,
    )

    g_sq = compute_crop_geometry(1920, 1080, aspect_ratio="1:1")
    assert g_sq == CropGeometry(
        crop_width=1080,
        crop_height=1080,
        output_width=1080,
        output_height=1080,
        y1=0,
    )


def test_compute_crop_geometry_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        compute_crop_geometry(1920, 1080, aspect_ratio="16:9")
    with pytest.raises(ValueError, match="positive"):
        compute_crop_geometry(0, 1080, aspect_ratio="9:16")


def test_overlap_and_median_filter() -> None:
    assert overlap((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert overlap((0, 0, 10, 10), (20, 20, 10, 10)) == pytest.approx(0.0)
    filtered = median_filter(np.array([10.0, 100.0, 12.0, 11.0]), radius=1)
    assert filtered.tolist() == pytest.approx([55.0, 12.0, 12.0, 11.5])


def test_smooth_path_stays_within_bounds() -> None:
    target = np.linspace(100.0, 1800.0, 60)
    subject_w = np.full(60, 150.0)
    path = smooth_path(target, subject_w, width=1920, crop_width=603, fps=30.0)
    assert len(path) == 60
    assert path.min() >= 603 / 2 - 1e-6
    assert path.max() <= 1920 - 603 / 2 + 1e-6


def test_select_torch_device_prefers_cuda_then_mps_then_cpu() -> None:
    def make_torch(cuda: bool, mps: bool):
        return SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: cuda),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
            device=lambda name: f"device:{name}",
        )

    assert select_torch_device(make_torch(True, True)) == "device:cuda"
    assert select_torch_device(make_torch(False, True)) == "device:mps"
    assert select_torch_device(make_torch(False, False)) == "device:cpu"


def test_assign_faces_and_plan_shot() -> None:
    people = [(500.0, 100.0, 200.0, 500.0, 0.95)]
    faces = [(560.0, 130.0, 80.0, 80.0, 1.0), (50.0, 50.0, 40.0, 40.0, 0.9)]
    assigned = assign_faces(people, faces)
    assert assigned == {0: faces[0]}

    samples = [
        (0, people, [faces[0]]),
        (4, [(510.0, 100.0, 200.0, 500.0, 0.95)], [(570.0, 130.0, 80.0, 80.0, 1.0)]),
        (8, [(520.0, 100.0, 200.0, 500.0, 0.95)], [(580.0, 130.0, 80.0, 80.0, 1.0)]),
    ]
    tracks = person_tracks(samples, fps=30.0, width=1920, picture_height=1080)
    assert len(tracks) == 1

    path, view_width, mode = plan_shot(
        start=0,
        end=12,
        samples=samples,
        width=1920,
        crop_width=603,
        picture_height=1080,
        fps=30.0,
    )
    assert len(path) == 12
    assert view_width == 603
    assert mode == "face + body tracking"

    fallback_path, _, fallback_mode = plan_shot(
        start=0,
        end=10,
        samples=[(0, None, []), (4, None, [])],
        width=1920,
        crop_width=603,
        picture_height=1080,
        fps=30.0,
    )
    assert fallback_mode == "center hold"
    assert fallback_path.tolist() == pytest.approx([960.0] * 10)
    assert dominant_track([(0, [])], width=1920, crop_width=603, fps=30.0) is None


def test_render_frame_outputs_expected_dimensions() -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    geom = compute_crop_geometry(1920, 1080, aspect_ratio="9:16")
    out = render_frame(frame, center=960.0, view_width=geom.crop_width, geometry=geom)
    assert out.shape == (1920, 1080, 3)

    wide_out = render_frame(frame, center=960.0, view_width=754, geometry=geom)
    assert wide_out.shape == (1920, 1080, 3)


def test_reframe_video_validates_mode(tmp_path) -> None:
    with pytest.raises(ValueError, match="Invalid reframe mode"):
        reframe_video(tmp_path / "in.mp4", tmp_path / "out.mp4", mode="turbo")
