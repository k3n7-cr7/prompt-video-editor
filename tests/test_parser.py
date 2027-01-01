"""Unit tests for the Ollama AI instruction parser."""

from __future__ import annotations

import subprocess

import pytest

from prompt_video_editor.parser import (
    PRESETS,
    EditSettings,
    extract_json_object,
    get_preset_settings,
    parse_instruction,
    parse_settings_json,
    validate_settings,
)


def test_presets_and_settings_json() -> None:
    assert set(PRESETS) == {"reels", "shorts", "square", "podcast", "cinematic"}
    reels = get_preset_settings("Reels")
    assert reels.aspect_ratio == "9:16"
    assert reels.remove_silence is True

    with pytest.raises(ValueError, match="Unknown preset"):
        get_preset_settings("unknown")

    parsed = parse_settings_json('{"aspect_ratio": "1:1", "zoom": true}')
    assert parsed.aspect_ratio == "1:1"
    assert parsed.zoom is True


def test_extract_json_object_plain() -> None:
    raw = '{"duration": 30, "subtitles": true, "aspect_ratio": "9:16"}'
    assert extract_json_object(raw) == {
        "duration": 30,
        "subtitles": True,
        "aspect_ratio": "9:16",
    }


def test_extract_json_object_fenced_and_with_prose() -> None:
    raw = (
        "Here is your JSON:\n"
        "```json\n"
        '{"duration": null, "remove_silence": true, "style": "cinematic"}\n'
        "```\n"
        "Done!"
    )
    assert extract_json_object(raw) == {
        "duration": None,
        "remove_silence": True,
        "style": "cinematic",
    }


def test_extract_json_object_fallback_braces() -> None:
    raw = 'Output -> {"subtitles": false, "zoom": true} <- end'
    assert extract_json_object(raw) == {"subtitles": False, "zoom": True}


def test_extract_json_object_rejects_invalid() -> None:
    with pytest.raises(ValueError):
        extract_json_object("")
    with pytest.raises(ValueError):
        extract_json_object("no json here")
    with pytest.raises(ValueError):
        extract_json_object("[1, 2, 3]")


def test_validate_settings_defaults_and_normalization() -> None:
    settings = validate_settings({"subtitle_color": " Pink ", "style": "CINEMATIC"})
    assert settings == EditSettings(
        duration=None,
        subtitles=True,
        subtitle_color="pink",
        remove_silence=False,
        aspect_ratio="original",
        zoom=False,
        style="cinematic",
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"duration": 0},
        {"duration": -5},
        {"duration": True},
        {"duration": "30"},
        {"subtitles": "yes"},
        {"remove_silence": 1},
        {"zoom": "true"},
        {"subtitle_color": "orange"},
        {"aspect_ratio": "4:3"},
        {"style": "vintage"},
    ],
)
def test_validate_settings_rejects_invalid_values(payload: dict) -> None:
    with pytest.raises(ValueError):
        validate_settings(payload)


def test_parse_instruction_invokes_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("prompt_video_editor.parser.ensure_binary", lambda name: f"/usr/bin/{name}")

    def fake_run(cmd, **_kwargs):
        assert cmd[:3] == ["ollama", "run", "qwen3.5:4b"]
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout='```json\n{"duration": 15, "aspect_ratio": "9:16", "zoom": true}\n```',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    settings = parse_instruction("Make a 15s vertical clip with zoom")
    assert settings.duration == 15
    assert settings.aspect_ratio == "9:16"
    assert settings.zoom is True


def test_parse_instruction_handles_ollama_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("prompt_video_editor.parser.ensure_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="model not found"),
    )
    with pytest.raises(RuntimeError, match="model not found"):
        parse_instruction("Make a vertical reel")


def test_parse_instruction_rejects_empty_prompt() -> None:
    with pytest.raises(ValueError):
        parse_instruction("   ")
