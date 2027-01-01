"""Command-line interface for Prompt Video Editor."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from prompt_video_editor.parser import (
    DEFAULT_OLLAMA_MODEL,
    PRESETS,
    get_preset_settings,
    parse_instruction,
    parse_settings_json,
)
from prompt_video_editor.pipeline import PipelineOptions, run_pipeline
from prompt_video_editor.reframe import REFRAME_MODES
from prompt_video_editor.silence import (
    DEFAULT_MIN_SILENCE,
    DEFAULT_NOISE_DB,
    DEFAULT_PADDING,
)
from prompt_video_editor.subtitles import SUBTITLE_POSITIONS


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="prompt-video-editor",
        description="Edit a video from a natural-language prompt, preset, or JSON settings.",
    )
    parser.add_argument(
        "-i", "--input",
        default="input.mp4",
        help="Path to the input video file (default: input.mp4).",
    )
    parser.add_argument(
        "-o", "--output",
        default="output.mp4",
        help="Path to write the rendered output video (default: output.mp4).",
    )
    parser.add_argument(
        "-p", "--prompt",
        default=None,
        help="Editing instruction. If omitted (and no --preset/--settings-json), prompts interactively.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=None,
        help="Use a built-in editing preset without invoking Ollama.",
    )
    parser.add_argument(
        "--settings-json",
        default=None,
        help="Explicit JSON editing settings string (bypasses Ollama).",
    )
    parser.add_argument(
        "--ollama-model",
        default=DEFAULT_OLLAMA_MODEL,
        help=f"Ollama model used for command parsing (default: {DEFAULT_OLLAMA_MODEL}).",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Whisper model size for subtitle transcription (default: base).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional spoken language code for Whisper (e.g. en, es, hi).",
    )
    parser.add_argument(
        "--subtitle-position",
        choices=sorted(SUBTITLE_POSITIONS),
        default="bottom",
        help="Vertical subtitle alignment (default: bottom).",
    )
    parser.add_argument(
        "--noise-db",
        type=float,
        default=DEFAULT_NOISE_DB,
        help=f"Silence detection threshold in dB (default: {DEFAULT_NOISE_DB}).",
    )
    parser.add_argument(
        "--min-silence",
        type=float,
        default=DEFAULT_MIN_SILENCE,
        help=f"Minimum silence duration in seconds (default: {DEFAULT_MIN_SILENCE}).",
    )
    parser.add_argument(
        "--silence-padding",
        type=float,
        default=DEFAULT_PADDING,
        help=f"Audio padding kept around cuts in seconds (default: {DEFAULT_PADDING}).",
    )
    parser.add_argument(
        "--font",
        default="Arial",
        help="Subtitle font name (default: Arial).",
    )
    parser.add_argument(
        "--words-per-caption",
        type=int,
        default=1,
        help="Number of words grouped per subtitle event (default: 1).",
    )
    parser.add_argument(
        "--no-uppercase",
        action="store_true",
        help="Keep original word casing instead of uppercasing captions.",
    )
    parser.add_argument(
        "--no-animate",
        action="store_true",
        help="Disable pop-scale ASS animation on subtitles.",
    )
    parser.add_argument(
        "--reframe-mode",
        choices=REFRAME_MODES,
        default="accurate",
        help="Subject tracking mode: 'accurate' (face+person) or 'fast' (Haar face-only, no PyTorch).",
    )
    parser.add_argument(
        "--fast-crop",
        action="store_true",
        help="Use static FFmpeg center crop instead of subject-tracking smart reframe.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Preserve intermediate temporary files instead of cleaning them up.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse/resolve editing settings and exit without rendering.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning a process exit code."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.settings_json is not None:
            settings = parse_settings_json(args.settings_json)
        elif args.preset is not None:
            settings = get_preset_settings(args.preset)
        else:
            instruction = args.prompt
            if instruction is None:
                instruction = input("How do you want to edit your video? ")
            print("Understanding your instructions...")
            settings = parse_instruction(instruction, model=args.ollama_model)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"Error parsing instructions: {exc}", file=sys.stderr)
        return 1

    print("\nEditing settings:")
    print(json.dumps(settings.to_dict(), indent=4))

    if args.dry_run:
        return 0

    options = PipelineOptions(
        whisper_model=args.whisper_model,
        noise_db=args.noise_db,
        min_silence=args.min_silence,
        silence_padding=args.silence_padding,
        font_name=args.font,
        uppercase=not args.no_uppercase,
        words_per_caption=args.words_per_caption,
        animate_captions=not args.no_animate,
        subtitle_position=args.subtitle_position,
        whisper_language=args.language,
        reframe_mode=args.reframe_mode,
        fast_crop=args.fast_crop,
        keep_temp=args.keep_temp,
    )

    try:
        run_pipeline(
            input_path=args.input,
            output_path=args.output,
            settings=settings,
            options=options,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


def entrypoint() -> None:
    """Console script entry point."""
    raise SystemExit(main())
