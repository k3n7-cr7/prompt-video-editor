"""AI natural-language command parser backed by Ollama, plus built-in presets."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

from prompt_video_editor.media import ensure_binary

SUBTITLE_COLORS = ("yellow", "white", "red", "green", "blue", "pink")
ASPECT_RATIOS = ("original", "9:16", "1:1", "16:9")
STYLES = ("normal", "cinematic")

DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class EditSettings:
    """Validated editing configuration parsed from a user prompt."""

    duration: int | None = None
    subtitles: bool = True
    subtitle_color: str = "yellow"
    remove_silence: bool = False
    aspect_ratio: str = "original"
    zoom: bool = False
    style: str = "normal"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


PRESETS: dict[str, EditSettings] = {
    "reels": EditSettings(
        duration=None,
        subtitles=True,
        subtitle_color="yellow",
        remove_silence=True,
        aspect_ratio="9:16",
        zoom=False,
        style="normal",
    ),
    "shorts": EditSettings(
        duration=60,
        subtitles=True,
        subtitle_color="yellow",
        remove_silence=True,
        aspect_ratio="9:16",
        zoom=True,
        style="normal",
    ),
    "square": EditSettings(
        duration=None,
        subtitles=True,
        subtitle_color="white",
        remove_silence=True,
        aspect_ratio="1:1",
        zoom=False,
        style="normal",
    ),
    "podcast": EditSettings(
        duration=None,
        subtitles=True,
        subtitle_color="white",
        remove_silence=True,
        aspect_ratio="16:9",
        zoom=False,
        style="normal",
    ),
    "cinematic": EditSettings(
        duration=None,
        subtitles=False,
        subtitle_color="white",
        remove_silence=False,
        aspect_ratio="16:9",
        zoom=True,
        style="cinematic",
    ),
}


def get_preset_settings(name: str) -> EditSettings:
    """Return a built-in deterministic EditSettings preset by name."""
    key = name.strip().lower()
    if key not in PRESETS:
        choices = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset {name!r}. Choose one of: {choices}.")
    return PRESETS[key]


def parse_settings_json(raw_json: str) -> EditSettings:
    """Parse and validate explicit JSON editing settings without calling Ollama."""
    return validate_settings(extract_json_object(raw_json))


def build_parser_prompt(user_input: str) -> str:
    """Build the system/user prompt sent to the local Ollama model."""
    return f"""
You are an AI video editing command parser.

Convert the user's instruction into valid JSON.

Available settings:
- duration: positive integer or null
- subtitles: true or false
- subtitle_color: yellow, white, red, green, blue or pink
- remove_silence: true or false
- aspect_ratio: original, 9:16, 1:1 or 16:9
- zoom: true or false
- style: normal or cinematic

Default settings:
- duration: null
- subtitles: true
- subtitle_color: yellow
- remove_silence: false
- aspect_ratio: original
- zoom: false
- style: normal

Rules:
- Remove pauses or dead air: remove_silence is true.
- Vertical, Instagram Reels, TikTok or YouTube Shorts: 9:16.
- Square video: 1:1.
- Horizontal or landscape video: 16:9.
- Dynamic punch-in or zoom effect requested: zoom is true.
- Cinematic look or filmic grading requested: style is cinematic.

Return only valid JSON.
Do not include markdown or explanations.

User instruction: {user_input}
""".strip()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from potentially noisy or fenced LLM output."""
    text = raw_text.strip()
    if not text:
        raise ValueError("AI response was empty.")

    fence_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"Invalid AI response (no JSON object found): {raw_text}")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid AI JSON response: {raw_text}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}.")
    return parsed


def _require_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    value = data.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"'{key}' must be a boolean, got {value!r}.")
    return value


def _require_choice(
    data: dict[str, Any],
    key: str,
    default: str,
    allowed: tuple[str, ...],
) -> str:
    value = data.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"'{key}' must be a string, got {value!r}.")
    normalized = value.strip().lower()
    if normalized not in allowed:
        choices = ", ".join(allowed)
        raise ValueError(f"Invalid '{key}': {value!r}. Expected one of: {choices}.")
    return normalized


def validate_settings(data: dict[str, Any]) -> EditSettings:
    """Validate and normalize parsed editing settings."""
    if not isinstance(data, dict):
        raise ValueError("Editing settings must be a JSON object.")

    duration = data.get("duration")
    if duration is not None and (type(duration) is not int or duration <= 0):
        raise ValueError(f"'duration' must be a positive integer or null, got {duration!r}.")

    return EditSettings(
        duration=duration,
        subtitles=_require_bool(data, "subtitles", True),
        subtitle_color=_require_choice(data, "subtitle_color", "yellow", SUBTITLE_COLORS),
        remove_silence=_require_bool(data, "remove_silence", False),
        aspect_ratio=_require_choice(data, "aspect_ratio", "original", ASPECT_RATIOS),
        zoom=_require_bool(data, "zoom", False),
        style=_require_choice(data, "style", "normal", STYLES),
    )


def parse_instruction(
    user_input: str,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> EditSettings:
    """Invoke Ollama to convert a natural-language instruction into EditSettings."""
    cleaned = user_input.strip()
    if not cleaned:
        raise ValueError("Editing instruction cannot be empty.")

    ensure_binary("ollama")
    prompt = build_parser_prompt(cleaned)

    try:
        response = subprocess.run(
            ["ollama", "run", model, "--think=false", prompt],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Ollama timed out after {timeout}s while parsing instruction."
        ) from exc

    if response.returncode != 0:
        raise RuntimeError(f"Ollama error: {response.stderr.strip()}")

    raw_dict = extract_json_object(response.stdout)
    return validate_settings(raw_dict)
