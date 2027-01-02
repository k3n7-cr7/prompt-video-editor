"""Silence detection and dead-air removal using FFmpeg."""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path

from prompt_video_editor.media import ensure_binary, probe_video_info

DEFAULT_NOISE_DB = -25.0
DEFAULT_MIN_SILENCE = 0.3
DEFAULT_PADDING = 0.10


def validate_silence_params(
    noise_db: float,
    min_duration: float,
    padding: float,
) -> None:
    """Validate silence detection threshold, duration, and padding bounds."""
    if not math.isfinite(noise_db) or noise_db >= 0:
        raise ValueError(f"noise_db must be a finite negative value (dB), got {noise_db!r}.")
    if not math.isfinite(min_duration) or min_duration <= 0:
        raise ValueError(f"min_duration must be positive, got {min_duration!r}.")
    if not math.isfinite(padding) or padding < 0:
        raise ValueError(f"Silence padding must be non-negative, got {padding!r}.")


def compute_keep_segments(
    starts: list[float],
    ends: list[float],
    total_duration: float,
    padding: float = DEFAULT_PADDING,
) -> list[tuple[float, float]]:
    """Convert detected silence intervals into non-silent keep ranges."""
    if not math.isfinite(total_duration) or total_duration <= 0:
        raise ValueError("Total video duration must be positive.")
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("Silence padding must be non-negative.")

    unclosed_trailing = len(starts) > len(ends)
    normalized_ends = list(ends)
    if unclosed_trailing:
        normalized_ends.append(total_duration)

    keep: list[tuple[float, float]] = []
    current = 0.0
    last_index = len(starts) - 1

    for idx, (raw_start, raw_end) in enumerate(zip(starts, normalized_ends)):
        start = max(0.0, min(float(raw_start), total_duration))
        end = max(start, min(float(raw_end), total_duration))
        cut_start = 0.0 if start <= 0.0 else min(start + padding, total_duration)
        at_clip_end = (unclosed_trailing and idx == last_index) or end >= total_duration
        cut_end = total_duration if at_clip_end else max(end - padding, cut_start)

        if cut_start > current:
            keep.append((current, cut_start))

        current = max(current, cut_end)

    if current < total_duration:
        keep.append((current, total_duration))

    return keep


def build_silence_filter_graph(keep: list[tuple[float, float]]) -> str:
    """Build an FFmpeg filter_complex graph that trims and concatenates keep ranges."""
    if not keep:
        raise ValueError("At least one keep segment is required.")

    filters: list[str] = []
    concat_inputs: list[str] = []

    for index, (start, end) in enumerate(keep):
        filters.append(
            f"[0:v]trim=start={start:.6f}:end={end:.6f},setpts=PTS-STARTPTS[v{index}]"
        )
        filters.append(
            f"[0:a]atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS[a{index}]"
        )
        concat_inputs.append(f"[v{index}][a{index}]")

    filters.append(
        "".join(concat_inputs) + f"concat=n={len(keep)}:v=1:a=1[outv][outa]"
    )
    return ";".join(filters)


def remove_silence(
    input_path: str | Path = "input.mp4",
    output_path: str | Path = "no_silence.mp4",
    noise_db: float = DEFAULT_NOISE_DB,
    min_duration: float = DEFAULT_MIN_SILENCE,
    padding: float = DEFAULT_PADDING,
) -> Path:
    """Remove silent segments from input_path and return the resulting media path."""
    validate_silence_params(noise_db=noise_db, min_duration=min_duration, padding=padding)

    source = Path(input_path)
    destination = Path(output_path)

    ensure_binary("ffmpeg")
    info = probe_video_info(source)

    if not info.has_audio:
        print("No audio stream detected; skipping silence removal.")
        return source

    print("Detecting silent sections...")
    detect_filter = f"silencedetect=noise={noise_db:g}dB:d={min_duration:g}"
    detect_result = subprocess.run(
        [
            "ffmpeg",
            "-i", str(source),
            "-af", detect_filter,
            "-vn",
            "-f", "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if detect_result.returncode != 0:
        err_tail = detect_result.stderr.strip()[-500:]
        raise RuntimeError(f"FFmpeg silence detection failed: {err_tail}")

    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", detect_result.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", detect_result.stderr)]

    if not starts:
        print("No silent sections detected; keeping original clip.")
        return source

    keep = compute_keep_segments(starts, ends, info.duration, padding=padding)
    if not keep:
        raise RuntimeError("No usable non-silent footage found.")

    filter_graph = build_silence_filter_graph(keep)
    destination.parent.mkdir(parents=True, exist_ok=True)

    print("Removing silent sections...")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp_dir:
        script_path = Path(tmp_dir) / "silence_filter.txt"
        script_path.write_text(filter_graph, encoding="utf-8")

        trim_result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-loglevel", "error",
                "-i", str(source),
                "-filter_complex_script", str(script_path),
                "-map", "[outv]",
                "-map", "[outa]",
                "-c:v", "libx264",
                "-preset", "fast",
                "-c:a", "aac",
                str(destination),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if trim_result.returncode != 0:
            err_tail = trim_result.stderr.strip()[-500:]
            raise RuntimeError(f"FFmpeg silence removal failed: {err_tail}")

    new_duration = sum(end - start for start, end in keep)
    print("\nEditing completed!")
    print(f"Silent sections detected: {len(starts)}")
    print(f"Original duration: {info.duration:.2f}s")
    print(f"Edited duration: {new_duration:.2f}s")
    print(f"Time removed: {info.duration - new_duration:.2f}s")
    print(f"Saved as {destination}")

    return destination
