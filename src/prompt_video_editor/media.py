"""Shared FFmpeg/FFprobe inspection utilities."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass(frozen=True)
class VideoInfo:
    """Basic metadata probed from a media file."""

    width: int
    height: int
    duration: float
    has_audio: bool
    fps: float = 30.0


def ensure_binary(name: str) -> str:
    """Return the resolved executable path or raise FileNotFoundError."""
    path = shutil.which(name)
    if not path:
        raise FileNotFoundError(
            f"Required executable '{name}' was not found on PATH."
        )
    return path


def _parse_fps(raw_rate: str | None) -> float:
    if not raw_rate or raw_rate in ("0/0", "N/A"):
        return 30.0
    try:
        fps = float(Fraction(raw_rate))
    except (ValueError, ZeroDivisionError):
        return 30.0
    return fps if math.isfinite(fps) and fps > 0 else 30.0


def probe_video_info(video_path: str | Path) -> VideoInfo:
    """Probe dimensions, duration, FPS, and audio presence using ffprobe."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input video not found: {path}")

    ensure_binary("ffprobe")
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "stream=codec_type,width,height,avg_frame_rate:format=duration",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    video_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        raise ValueError(f"No video stream found in {path}")

    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
    raw_duration = payload.get("format", {}).get("duration")
    if raw_duration is None:
        raise ValueError(f"Could not determine duration for {path}")

    return VideoInfo(
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        duration=float(raw_duration),
        has_audio=has_audio,
        fps=_parse_fps(video_stream.get("avg_frame_rate")),
    )
