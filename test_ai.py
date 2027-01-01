"""Quick CLI utility to test AI instruction parsing via Ollama."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_video_editor.parser import DEFAULT_OLLAMA_MODEL, parse_instruction  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Ollama AI command parsing.")
    parser.add_argument("prompt", nargs="?", default=None, help="Editing instruction to parse.")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name.")
    args = parser.parse_args()

    command = args.prompt if args.prompt is not None else input("Enter your editing command: ")
    settings = parse_instruction(command, model=args.model)
    print(json.dumps(settings.to_dict(), indent=4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
