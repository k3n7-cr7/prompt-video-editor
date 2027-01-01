"""Quick CLI utility to inspect silent sections in a video file."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_video_editor.media import ensure_binary  # noqa: E402
from prompt_video_editor.silence import DEFAULT_MIN_SILENCE, DEFAULT_NOISE_DB  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a video for silent intervals.")
    parser.add_argument("-i", "--input", default="input.mp4", help="Input video path.")
    parser.add_argument("--noise-db", type=float, default=DEFAULT_NOISE_DB, help="Noise threshold in dB.")
    parser.add_argument("--min-silence", type=float, default=DEFAULT_MIN_SILENCE, help="Minimum silence duration (s).")
    args = parser.parse_args()

    ensure_binary("ffmpeg")
    source = Path(args.input)
    if not source.is_file():
        print(f"Input video not found: {source}", file=sys.stderr)
        return 1

    print("Analyzing video for silence...")
    result = subprocess.run(
        [
            "ffmpeg",
            "-i", str(source),
            "-af", f"silencedetect=noise={args.noise_db:g}dB:d={args.min_silence:g}",
            "-vn",
            "-f", "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        print("FFmpeg error:", result.stderr, file=sys.stderr)
        return 1

    starts = re.findall(r"silence_start: ([\d.]+)", result.stderr)
    ends = re.findall(r"silence_end: ([\d.]+)", result.stderr)

    print("\nDetected silent sections:")
    for start, end in zip(starts, ends):
        duration = float(end) - float(start)
        print(f"Start: {start}s | End: {end}s | Duration: {duration:.2f}s")
    print("\nTotal silent sections:", len(starts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
