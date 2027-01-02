"""Real FFmpeg/FFprobe integration smoke tests using synthetic lavfi clips."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from prompt_video_editor.framing_editor import Project
from prompt_video_editor.media import probe_video_info
from prompt_video_editor.parser import EditSettings
from prompt_video_editor.pipeline import (
    PipelineOptions,
    build_ffmpeg_command,
    build_video_filters,
    run_pipeline,
)
from prompt_video_editor.reframe import reframe_video
from prompt_video_editor.silence import remove_silence
from prompt_video_editor.subtitles import build_ass_document

pytestmark = pytest.mark.integration

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_synthetic_clip(dest: Path) -> Path:
    """Create a 3s 640x360 MP4 with tone (0-1s, 2-3s) and silence (1-2s)."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=3",
            "-f", "lavfi", "-i", "aevalsrc=if(between(t\\,1\\,2)\\,0\\,0.4*sin(2*PI*440*t)):s=44100:d=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(dest),
        ],
        check=True,
    )
    return dest


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not available on PATH")
def test_real_ffmpeg_silence_pipeline_and_framing(tmp_path: Path) -> None:
    source = _make_synthetic_clip(tmp_path / "source.mp4")

    info = probe_video_info(source)
    assert info.width == 640
    assert info.height == 360
    assert info.has_audio is True
    assert info.duration == pytest.approx(3.0, abs=0.2)

    # 1. Real silence removal on 1-2s silent gap
    no_silence = remove_silence(source, tmp_path / "no_silence.mp4")
    trimmed_info = probe_video_info(no_silence)
    assert trimmed_info.has_audio is True
    assert trimmed_info.duration < 2.5

    # 2. Real FFmpeg render via run_pipeline with zoom + cinematic
    out_video = run_pipeline(
        source,
        tmp_path / "out_fast.mp4",
        EditSettings(
            duration=2,
            subtitles=False,
            remove_silence=False,
            aspect_ratio="9:16",
            zoom=True,
            style="cinematic",
        ),
        PipelineOptions(fast_crop=True),
    )
    out_info = probe_video_info(out_video)
    assert (out_info.width, out_info.height) == (1080, 1920)
    assert out_info.has_audio is True
    assert out_info.duration == pytest.approx(2.0, abs=0.25)

    # 3. Burn real ASS subtitles alongside zoom + cinematic filters
    ass_file = tmp_path / "sample.ass"
    ass_file.write_text(
        build_ass_document(
            [{"words": [{"word": "hello", "start": 0.0, "end": 0.8}]}],
            width=1080,
            height=1920,
            font_name="Arial",
        ),
        encoding="utf-8",
    )
    sub_out = tmp_path / "out_ass.mp4"
    filters = build_video_filters(
        "9:16",
        ass_path=ass_file,
        zoom=True,
        style="cinematic",
        target_width=1080,
        target_height=1920,
        fps=info.fps,
    )
    subprocess.run(
        build_ffmpeg_command(
            source_path=source,
            output_path=sub_out,
            filters=filters,
            duration=2,
            has_audio=True,
        ),
        check=True,
    )
    sub_info = probe_video_info(sub_out)
    assert (sub_info.width, sub_info.height) == (1080, 1920)
    assert sub_info.has_audio is True
    assert sub_info.duration == pytest.approx(2.0, abs=0.25)

    # 4. Fast Haar-only smart reframing without PyTorch
    reframed = reframe_video(
        source,
        tmp_path / "reframed.mp4",
        aspect_ratio="9:16",
        duration=1,
        output_size=(360, 640),
        mode="fast",
    )
    reframed_info = probe_video_info(reframed)
    assert (reframed_info.width, reframed_info.height) == (360, 640)
    assert reframed_info.has_audio is True

    # 5. Framing editor Project.render on matched wide + vertical renders
    short_wide = tmp_path / "wide_1s.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(short_wide),
        ],
        check=True,
    )
    short_vert = reframe_video(
        short_wide,
        tmp_path / "vert_1s.mp4",
        aspect_ratio="9:16",
        output_size=(360, 640),
        mode="fast",
    )
    proj = Project(source=short_wide, base=short_vert, use_preset=False)
    proj.save([[0, 15, [[0, 250], [14, 380]]]])
    repaired = proj.render(tmp_path / "repaired.mp4")
    repaired_info = probe_video_info(repaired)
    assert (repaired_info.width, repaired_info.height) == (360, 640)
