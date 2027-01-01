"""Unit tests for ASS subtitle formatting and generation."""

from __future__ import annotations

from prompt_video_editor.subtitles import (
    ASS_COLORS,
    build_ass_document,
    collect_caption_events,
    escape_ass_text,
    format_ass_timestamp,
)


def test_format_ass_timestamp() -> None:
    assert format_ass_timestamp(0.0) == "0:00:00.00"
    assert format_ass_timestamp(65.432) == "0:01:05.43"
    assert format_ass_timestamp(3661.5) == "1:01:01.50"
    assert format_ass_timestamp(-1.0) == "0:00:00.00"


def test_escape_ass_text() -> None:
    assert escape_ass_text(r"hello {world}\n") == r"hello \{world\}\\n"


def test_collect_caption_events_word_grouping_and_duration_limit() -> None:
    segments = [
        {
            "words": [
                {"word": " hello", "start": 0.0, "end": 0.4},
                {"word": " world", "start": 0.4, "end": 0.9},
                {"word": " today", "start": 0.9, "end": 1.6},
                {"word": " skipped", "start": 1.5, "end": 2.0},
            ]
        }
    ]
    events = collect_caption_events(
        segments,
        words_per_caption=2,
        duration_limit=1,
        uppercase=False,
    )
    assert events == [
        ("0:00:00.00", "0:00:00.90", "hello world"),
        ("0:00:00.90", "0:00:01.00", "today"),
    ]


def test_build_ass_document_scales_to_original_landscape_resolution() -> None:
    doc = build_ass_document(
        segments=[{"words": [{"word": "hi", "start": 0.0, "end": 0.5}]}],
        width=1920,
        height=1080,
        color="blue",
        animate=False,
    )
    assert "PlayResX: 1920" in doc
    assert "PlayResY: 1080" in doc
    assert ASS_COLORS["blue"] in doc
    assert "Dialogue: 0,0:00:00.00,0:00:00.50,Default,,0,0,0,,HI\n" in doc


def test_build_ass_document_positions() -> None:
    import pytest

    segs = [{"words": [{"word": "top", "start": 0.0, "end": 0.5}]}]
    top_doc = build_ass_document(segs, 1080, 1920, position="top", animate=False)
    center_doc = build_ass_document(segs, 1080, 1920, position="center", animate=False)
    assert ",8,30,30," in top_doc
    assert ",5,30,30,0,1\n" in center_doc

    with pytest.raises(ValueError, match="Invalid subtitle position"):
        build_ass_document(segs, 1080, 1920, position="left")
