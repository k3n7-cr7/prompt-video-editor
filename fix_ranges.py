"""Backward-compatible entry point for the framing correction editor."""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_video_editor.framing_editor import Project, main  # noqa: E402

__all__ = ["Project", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
