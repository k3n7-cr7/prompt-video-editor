"""End-to-end video editing orchestration pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile

from prompt_video_editor.media import VideoInfo, ensure_binary, probe_video_info
from prompt_video_editor.parser import EditSettings
from prompt_video_editor.silence import (
    DEFAULT_MIN_SILENCE,
    DEFAULT_NOISE_DB,
    DEFAULT_PADDING,
    remove_silence,
)
from prompt_video_editor.subtitles import generate_subtitles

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


def build_video_filters(
    aspect_ratio: str,
    ass_path: Path | None = None,
) -> list[str]:
    """Build the ordered FFmpeg -vf filter chain."""
    filters: list[str] = []
    if aspect_ratio in RESOLUTIONS:
        width, height = RESOLUTIONS[aspect_ratio]
        filters.append(
            f"scale={width}:{height}:"
            "force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1"
        )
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
) -> Path:
    """Execute silence removal, captioning, aspect framing, and FFmpeg export."""
    opts = options or PipelineOptions()
    source = Path(input_path)
    destination = Path(output_path)

    ensure_binary("ffmpeg")
    info = probe_video_info(source)

    if settings.zoom or settings.style != "normal":
        print(
            "Note: 'zoom' and 'cinematic' style effects are scheduled in issue #12 "
            "and will be ignored in this render."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="pve_"))

    try:
        working_video = source

        if settings.remove_silence:
            print("\nRemoving awkward pauses...")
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
        if settings.aspect_ratio in RESOLUTIONS:
            print(f"Converting video to {settings.aspect_ratio}...")

        ass_path: Path | None = None
        if settings.subtitles:
            if not info.has_audio:
                print("Warning: No audio stream found; skipping Whisper subtitles.")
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
                )

        filters = build_video_filters(settings.aspect_ratio, ass_path=ass_path)
        command = build_ffmpeg_command(
            source_path=working_video,
            output_path=destination,
            filters=filters,
            duration=settings.duration,
            has_audio=info.has_audio,
        )

        print("\nRendering your video...")
        subprocess.run(command, check=True)
        print("\nAI video editing completed!")
        print(f"Saved as {destination}")
        return destination
    finally:
        if opts.keep_temp:
            print(f"Kept temporary files in {temp_root}")
        else:
            shutil.rmtree(temp_root, ignore_errors=True)
