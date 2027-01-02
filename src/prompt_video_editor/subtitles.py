"""Whisper transcription and ASS subtitle generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

ASS_COLORS: dict[str, str] = {
    "yellow": "&H0000FFFF",
    "white": "&H00FFFFFF",
    "red": "&H000000FF",
    "green": "&H0000FF00",
    "blue": "&H00FF0000",
    "pink": "&H00CBC0FF",
}

SUBTITLE_POSITIONS: dict[str, int] = {
    "bottom": 2,
    "center": 5,
    "top": 8,
}

POP_ANIMATION = (
    r"{\fscx75\fscy75"
    r"\t(0,100,\fscx115\fscy115)"
    r"\t(100,180,\fscx100\fscy100)}"
)


def sanitize_font_name(font_name: str) -> str:
    """Validate and normalize a font family name for safe ASS header output."""
    if not isinstance(font_name, str):
        raise ValueError("font_name must be a string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in font_name) or any(
        ch in font_name for ch in (",", "{", "}", "\n", "\r")
    ):
        raise ValueError(
            "Invalid font_name: commas, braces, newlines, and control characters are not allowed."
        )
    cleaned = font_name.strip()
    return cleaned or "Arial"


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cc."""
    cs = max(0, round(seconds * 100))
    hours, cs = divmod(cs, 360000)
    minutes, cs = divmod(cs, 6000)
    secs, cs = divmod(cs, 100)
    return f"{hours}:{minutes:02}:{secs:02}.{cs:02}"


def escape_ass_text(text: str) -> str:
    """Escape characters that carry special meaning inside ASS dialogue lines."""
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def collect_caption_events(
    segments: list[dict[str, Any]],
    words_per_caption: int = 1,
    duration_limit: int | None = None,
    uppercase: bool = True,
) -> list[tuple[str, str, str]]:
    """Build (start_ts, end_ts, text) caption events from Whisper segments."""
    if words_per_caption < 1:
        raise ValueError("words_per_caption must be at least 1.")

    events: list[tuple[str, str, str]] = []
    buffer: list[dict[str, Any]] = []

    def flush_buffer() -> None:
        if not buffer:
            return
        start_time = float(buffer[0]["start"])
        end_time = float(buffer[-1]["end"])
        if duration_limit is not None:
            end_time = min(end_time, float(duration_limit))
        start_ts = format_ass_timestamp(start_time)
        end_ts = format_ass_timestamp(end_time)
        if start_ts == end_ts:
            buffer.clear()
            return
        joined = " ".join(str(item["word"]).strip() for item in buffer).strip()
        if joined:
            if uppercase:
                joined = joined.upper()
            events.append((start_ts, end_ts, escape_ass_text(joined)))
        buffer.clear()

    for segment in segments:
        words = segment.get("words", [])
        if not words:
            continue
        for word in words:
            start_val = float(word["start"])
            if duration_limit is not None and start_val >= duration_limit:
                continue
            if not str(word.get("word", "")).strip():
                continue
            buffer.append(word)
            if len(buffer) >= words_per_caption:
                flush_buffer()
        flush_buffer()

    return events


def build_ass_document(
    segments: list[dict[str, Any]],
    width: int,
    height: int,
    color: str = "yellow",
    duration_limit: int | None = None,
    font_name: str = "Arial",
    uppercase: bool = True,
    words_per_caption: int = 1,
    animate: bool = True,
    position: str = "bottom",
) -> str:
    """Render an ASS subtitle script scaled to the target video resolution."""
    if width <= 0 or height <= 0:
        raise ValueError("Subtitle PlayRes dimensions must be positive.")

    safe_font = sanitize_font_name(font_name)
    pos_key = position.strip().lower()
    if pos_key not in SUBTITLE_POSITIONS:
        choices = ", ".join(SUBTITLE_POSITIONS)
        raise ValueError(f"Invalid subtitle position {position!r}. Choose one of: {choices}.")

    alignment = SUBTITLE_POSITIONS[pos_key]
    selected_color = ASS_COLORS.get(color, ASS_COLORS["yellow"])
    raw_size = round(min(width, height) * 0.088) if width < height else round(height * 0.065)
    if (width, height) == (1080, 1920):
        raw_size = round(height * 0.052)
    font_size = min(160, max(16, raw_size))
    margin_v = 0 if alignment == 5 else round(height * 0.094)

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{safe_font},{font_size},{selected_color},"
        f"&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,2,{alignment},30,30,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events = collect_caption_events(
        segments,
        words_per_caption=words_per_caption,
        duration_limit=duration_limit,
        uppercase=uppercase,
    )
    prefix = POP_ANIMATION if animate else ""
    lines = [
        f"Dialogue: 0,{start},{end},Default,,0,0,0,,{prefix}{text}\n"
        for start, end, text in events
    ]
    return header + "".join(lines)


def generate_subtitles(
    video_path: str | Path,
    output_ass_path: str | Path,
    width: int,
    height: int,
    color: str = "yellow",
    duration_limit: int | None = None,
    whisper_model: str = "base",
    font_name: str = "Arial",
    uppercase: bool = True,
    words_per_caption: int = 1,
    animate: bool = True,
    position: str = "bottom",
    language: str | None = None,
) -> Path:
    """Transcribe video_path with Whisper and write an ASS subtitle file."""
    import whisper

    safe_font = sanitize_font_name(font_name)
    print("\nLoading Whisper model...")
    model = whisper.load_model(whisper_model)

    print("Transcribing video...")
    transcribe_kwargs: dict[str, Any] = {"word_timestamps": True}
    if language:
        transcribe_kwargs["language"] = language
    result = model.transcribe(str(video_path), **transcribe_kwargs)

    ass_content = build_ass_document(
        segments=result.get("segments", []),
        width=width,
        height=height,
        color=color,
        duration_limit=duration_limit,
        font_name=safe_font,
        uppercase=uppercase,
        words_per_caption=words_per_caption,
        animate=animate,
        position=position,
    )

    ass_path = Path(output_ass_path)
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(ass_content, encoding="utf-8")
    print("Animated captions generated!")
    return ass_path
