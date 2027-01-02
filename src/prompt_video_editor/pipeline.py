"""End-to-end video editing orchestration pipeline."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from prompt_video_editor.media import VideoInfo, ensure_binary, probe_video_info
from prompt_video_editor.parser import EditSettings
from prompt_video_editor.silence import (
    DEFAULT_MIN_SILENCE,
    DEFAULT_NOISE_DB,
    DEFAULT_PADDING,
    remove_silence,
)
from prompt_video_editor.subtitles import generate_subtitles

SMART_REFRAME_ASPECTS = ("9:16", "1:1")
REFRAME_MODES = ("accurate", "fast")


def reframe_video(*args, **kwargs):
    """Lazily load and invoke the smart reframer (avoids requiring cv2/numpy for --help)."""
    from prompt_video_editor.reframe import reframe_video as _impl

    return _impl(*args, **kwargs)

RESOLUTIONS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}


@dataclass(frozen=True)
class PipelineOptions:
    """Runtime options controlling non-AI rendering behavior."""

    whisper_model: str = "base"
    noise_db: float = DEFAULT_NOISE_DB
    min_silence: float = DEFAULT_MIN_SILENCE
    silence_padding: float = DEFAULT_PADDING
    font_name: str = "Arial"
    uppercase: bool = True
    words_per_caption: int = 1
    animate_captions: bool = True
    subtitle_position: str = "bottom"
    whisper_language: str | None = None
    reframe_mode: str = "accurate"
    fast_crop: bool = False
    keep_temp: bool = False


def resolve_target_dimensions(
    aspect_ratio: str,
    info: VideoInfo,
) -> tuple[int, int]:
    """Return output (width, height) for the requested aspect ratio."""
    if aspect_ratio in RESOLUTIONS:
        return RESOLUTIONS[aspect_ratio]
    return info.width, info.height


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for use inside an FFmpeg filter argument."""
    value = str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return f"'{value}'"


def build_zoom_filter(width: int, height: int, fps: float = 30.0) -> str:
    """Build a subtle dynamic push-in/out FFmpeg zoompan filter preserving FPS and size."""
    safe_fps = fps if fps > 0 else 30.0
    return (
        "zoompan="
        "z='1+0.06*abs(sin(PI*it/6))':"
        "x='iw/2-(iw/zoom/2)':"
        "y='ih/2-(ih/zoom/2)':"
        f"d=1:s={width}x{height}:fps={safe_fps:g},"
        "setsar=1"
    )


def build_cinematic_filters() -> list[str]:
    """Build subtle filmic contrast, warm-highlight/cool-shadow balance, and vignette filters."""
    return [
        "eq=contrast=1.08:saturation=1.12:brightness=-0.02",
        "colorbalance=rs=0.02:gs=0.0:bs=-0.03:rh=0.02:gh=0.01:bh=-0.02",
        "vignette=PI/5",
    ]


def build_video_filters(
    aspect_ratio: str,
    ass_path: Path | None = None,
    *,
    already_framed: bool = False,
    zoom: bool = False,
    style: str = "normal",
    target_width: int = 1080,
    target_height: int = 1920,
    fps: float = 30.0,
) -> list[str]:
    """Build the ordered FFmpeg -vf filter chain."""
    filters: list[str] = []
    if not already_framed and aspect_ratio in RESOLUTIONS:
        width, height = RESOLUTIONS[aspect_ratio]
        filters.append(
            f"scale={width}:{height}:"
            "force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1"
        )
    if zoom:
        filters.append(build_zoom_filter(target_width, target_height, fps=fps))
    if style == "cinematic":
        filters.extend(build_cinematic_filters())
    if ass_path is not None:
        filters.append(f"ass={escape_ffmpeg_filter_path(ass_path)}")
    return filters


def build_ffmpeg_command(
    source_path: Path,
    output_path: Path,
    filters: list[str],
    duration: int | None = None,
    has_audio: bool = True,
) -> list[str]:
    """Build the final FFmpeg render command."""
    command = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-i", str(source_path),
    ]
    if duration is not None:
        command.extend(["-t", str(duration)])
    if filters:
        command.extend(["-vf", ",".join(filters)])

    command.extend(["-c:v", "libx264", "-preset", "fast"])
    if has_audio:
        command.extend(["-c:a", "aac"])
    else:
        command.append("-an")
    command.extend(["-movflags", "+faststart", str(output_path)])
    return command


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    settings: EditSettings,
    options: PipelineOptions | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> Path:
    """Execute silence removal, smart reframing, captioning, effects, and FFmpeg export."""
    opts = options or PipelineOptions()
    source = Path(input_path)
    destination = Path(output_path)

    def emit(message: str) -> None:
        print(message)
        if log_fn is not None:
            log_fn(message)

    ensure_binary("ffmpeg")
    info = probe_video_info(source)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="pve_"))

    try:
        working_video = source

        if settings.remove_silence:
            emit("Removing awkward pauses...")
            no_silence_path = temp_root / "no_silence.mp4"
            working_video = remove_silence(
                input_path=working_video,
                output_path=no_silence_path,
                noise_db=opts.noise_db,
                min_duration=opts.min_silence,
                padding=opts.silence_padding,
            )
            info = probe_video_info(working_video)

        target_width, target_height = resolve_target_dimensions(
            settings.aspect_ratio, info
        )
        already_framed = False

        if settings.aspect_ratio in SMART_REFRAME_ASPECTS and not opts.fast_crop:
            emit(f"Smart reframing video to {settings.aspect_ratio}...")
            reframed_path = temp_root / "reframed.mp4"
            working_video = reframe_video(
                input_path=working_video,
                output_path=reframed_path,
                aspect_ratio=settings.aspect_ratio,
                duration=settings.duration,
                output_size=(target_width, target_height),
                mode=opts.reframe_mode,
            )
            info = probe_video_info(working_video)
            already_framed = True
        elif settings.aspect_ratio in RESOLUTIONS:
            emit(f"Converting video to {settings.aspect_ratio}...")

        ass_path: Path | None = None
        if settings.subtitles:
            if not info.has_audio:
                emit("Warning: No audio stream found; skipping Whisper subtitles.")
            else:
                ass_path = generate_subtitles(
                    video_path=working_video,
                    output_ass_path=temp_root / "animated.ass",
                    width=target_width,
                    height=target_height,
                    color=settings.subtitle_color,
                    duration_limit=settings.duration,
                    whisper_model=opts.whisper_model,
                    font_name=opts.font_name,
                    uppercase=opts.uppercase,
                    words_per_caption=opts.words_per_caption,
                    animate=opts.animate_captions,
                    position=opts.subtitle_position,
                    language=opts.whisper_language,
                )

        filters = build_video_filters(
            settings.aspect_ratio,
            ass_path=ass_path,
            already_framed=already_framed,
            zoom=settings.zoom,
            style=settings.style,
            target_width=target_width,
            target_height=target_height,
            fps=info.fps,
        )
        command = build_ffmpeg_command(
            source_path=working_video,
            output_path=destination,
            filters=filters,
            duration=settings.duration,
            has_audio=info.has_audio,
        )

        emit("Rendering your video...")
        subprocess.run(command, check=True)
        emit("AI video editing completed!")
        emit(f"Saved as {destination}")
        return destination
    finally:
        if opts.keep_temp:
            print(f"Kept temporary files in {temp_root}")
        else:
            shutil.rmtree(temp_root, ignore_errors=True)
