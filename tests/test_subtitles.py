"""Unit tests for ASS subtitle formatting and generation."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

from prompt_video_editor.subtitles import (
    ASS_COLORS,
    build_ass_document,
    collect_caption_events,
    escape_ass_text,
    format_ass_timestamp,
    generate_subtitles,
    sanitize_font_name,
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


def test_sanitize_font_name_and_scaling_bounds() -> None:
    assert sanitize_font_name("  Montserrat  ") == "Montserrat"
    assert sanitize_font_name("   ") == "Arial"
    for bad in ("Arial, Bold", "Arial\nEvil", "Arial{tag}", "Arial\x00"):
        with pytest.raises(ValueError, match="Invalid font_name"):
            sanitize_font_name(bad)

    tiny_doc = build_ass_document([], width=320, height=240)
    assert "Style: Default,Arial,16," in tiny_doc

    uhd_doc = build_ass_document([], width=2160, height=3840)
    assert "Style: Default,Arial,160," in uhd_doc


def test_generate_subtitles_with_mocked_whisper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict] = []

    class FakeModel:
        def transcribe(self, path, **kwargs):
            calls.append({"path": path, **kwargs})
            return {"segments": [{"words": [{"word": "namaste", "start": 0.0, "end": 0.6}]}]}

    fake_whisper = ModuleType("whisper")
    fake_whisper.load_model = lambda name: FakeModel()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)

    ass_out = generate_subtitles(
        video_path=tmp_path / "clip.mp4",
        output_ass_path=tmp_path / "out.ass",
        width=1080,
        height=1920,
        font_name="Montserrat",
        language="hi",
        animate=False,
    )
    assert ass_out.is_file()
    text = ass_out.read_text(encoding="utf-8")
    assert "Style: Default,Montserrat," in text
    assert "NAMASTE" in text
    assert calls == [{"path": str(tmp_path / "clip.mp4"), "word_timestamps": True, "language": "hi"}]
