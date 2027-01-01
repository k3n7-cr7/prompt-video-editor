"""Backward-compatible silence removal wrapper."""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_video_editor.silence import remove_silence  # noqa: E402

__all__ = ["remove_silence"]

if __name__ == "__main__":
    remove_silence()
