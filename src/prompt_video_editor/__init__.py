"""Prompt Video Editor core package."""

from __future__ import annotations

from typing import Any

from prompt_video_editor.parser import EditSettings, parse_instruction
from prompt_video_editor.pipeline import PipelineOptions, run_pipeline
from prompt_video_editor.silence import remove_silence
from prompt_video_editor.subtitles import generate_subtitles

__all__ = [
    "EditSettings",
    "PipelineOptions",
    "generate_subtitles",
    "parse_instruction",
    "reframe_video",
    "remove_silence",
    "run_pipeline",
]


def __getattr__(name: str) -> Any:
    if name == "reframe_video":
        from prompt_video_editor.reframe import reframe_video

        return reframe_video
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
