"""Backward-compatible wrapper for V3 smart vertical reframing."""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_video_editor.reframe import main, reframe_video  # noqa: E402

__all__ = ["main", "reframe_video"]

if __name__ == "__main__":
    main()
