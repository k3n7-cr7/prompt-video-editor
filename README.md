# Prompt Video Editor

[![CI](https://github.com/k3n7-cr7/prompt-video-editor/actions/workflows/ci.yml/badge.svg)](https://github.com/k3n7-cr7/prompt-video-editor/actions/workflows/ci.yml)
[![FFmpeg Integration](https://github.com/k3n7-cr7/prompt-video-editor/actions/workflows/integration.yml/badge.svg)](https://github.com/k3n7-cr7/prompt-video-editor/actions/workflows/integration.yml)
[![Build](https://github.com/k3n7-cr7/prompt-video-editor/actions/workflows/release-build.yml/badge.svg)](https://github.com/k3n7-cr7/prompt-video-editor/actions/workflows/release-build.yml)

An AI prompt-driven local video editing suite powered by **Ollama**, **OpenAI Whisper**, **FFmpeg**, **OpenCV**, and **PyTorch**. Turn raw landscape or talking-head videos into vertical reels, square clips, or polished widescreen edits using natural language, built-in presets, or explicit JSON settings—100% locally.

---

## Features

- **Natural-Language Prompt Parsing (`Ollama`)**: Converts plain English instructions into validated JSON editing configs (`duration`, `subtitles`, `subtitle_color`, `remove_silence`, `aspect_ratio`, `zoom`, `style`), with deterministic `--preset` and `--settings-json` modes when running without Ollama.
- **Smart Subject-Tracking Reframe (`9:16` & `1:1`)**: Shot-aware scene-cut detection (`FFmpeg`), persistent letterbox masking, OpenCV Haar frontal/profile face detection, and `torchvision` Faster R-CNN person tracking with CUDA, Apple Silicon MPS, and CPU fallback—plus a lightweight `--reframe-mode fast` (face-only, no PyTorch) and `--fast-crop` (static FFmpeg crop).
- **Automatic Silence Removal**: Detects dead air with FFmpeg `silencedetect`, preserves configurable padding around speech, skips audio-less/zero-silence clips safely, and uses `-filter_complex_script` for long timelines.
- **Animated Whisper Captions**: Word-level or grouped phrase `.ass` subtitles scaled to the actual output resolution (`PlayResX` / `PlayResY`), with customizable font, color, casing, pop animation, language, and vertical position (`bottom`, `center`, `top`).
- **Dynamic Zoom & Cinematic Look**: Supports subtle `zoompan` punch-in/out motion and `cinematic` filmic grading (`eq`, `colorbalance`, `vignette`) synced to source FPS.
- **Interactive Framing Repair Editor (`fix_ranges.py`)**: Tkinter timeline UI + headless `--export` mode to override auto-reframed ranges with cosine-eased pan/hold keyframes and patch them onto the vertical render.

---

## Project Architecture

```text
prompt-video-editor/
├── src/prompt_video_editor/
│   ├── cli.py              # CLI argument parser and entrypoint
│   ├── parser.py           # Ollama prompt parser, presets, JSON validation
│   ├── pipeline.py         # End-to-end orchestration, zoom/cinematic filters, FFmpeg render
│   ├── silence.py          # FFmpeg silencedetect & trim/concat dead-air removal
│   ├── subtitles.py        # Whisper transcription & styled ASS subtitle builder
│   ├── reframe.py          # Shot-aware face + person tracking reframer (9:16, 1:1)
│   ├── framing_editor.py   # Tkinter framing repair GUI & headless MP4 exporter
│   ├── server.py           # FastAPI backend & render queue for PromptCut Studio UI
│   ├── web/                # PromptCut Studio HTML/CSS/JS frontend assets
│   └── media.py            # Shared FFprobe metadata & binary checks
├── tests/                  # Unit tests + synthetic FFmpeg lavfi integration tests
├── serve.py                # PromptCut Studio Web UI launcher (`prompt-video-editor-ui`)
├── main.py                 # Backward-compatible CLI wrapper
├── remove_silence.py       # Backward-compatible silence removal wrapper
├── fix_ranges.py           # Backward-compatible framing editor wrapper
├── test_reframe_smooth.py  # Backward-compatible smart reframer wrapper
├── test_ai.py              # Quick standalone prompt-parser check
└── test_silence.py         # Quick standalone silence-analysis check
```

---

## Prerequisites

1. **Python 3.10+**
2. **FFmpeg & FFprobe** on `PATH`:
   - macOS: `brew install ffmpeg`
   - Ubuntu/Debian: `sudo apt-get install ffmpeg`
3. **Ollama** (only needed for natural-language `--prompt` mode; optional if using `--preset` or `--settings-json`):
   ```bash
   ollama pull qwen3.5:4b
   ```

---

## Installation

### Standard install (core + fast face-only reframe)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Full install (includes Web UI + PyTorch + torchvision for `accurate` person-tracking reframe)
```bash
pip install -e ".[ui,reframe,dev]"
# or:
pip install -r requirements.txt
```

---

## Usage

### 0. Studio Web UI (Local Server)
```bash
python serve.py --port 8000
# or: prompt-video-editor-ui --port 8000
```
Open `http://127.0.0.1:8000` in your browser for drag-and-drop uploads, AI prompt parsing, visual creator font picker, live subtitle/style preview, and one-click MP4 rendering.

### 1. Natural-Language Prompt Mode (Ollama)
```bash
python main.py \
  --input lecture.mp4 \
  --output reel.mp4 \
  --prompt "Make a 30s vertical reel with yellow subtitles, remove pauses, and cinematic look"
```

### 2. Deterministic Preset Mode (No Ollama Required)
Available presets: `reels`, `shorts`, `square`, `podcast`, `cinematic`.
```bash
python main.py -i talk.mp4 -o short.mp4 --preset shorts --reframe-mode fast
```

### 3. Explicit JSON Mode (No Ollama Required)
```bash
python main.py -i talk.mp4 -o out.mp4 \
  --settings-json '{"duration": 20, "aspect_ratio": "9:16", "subtitles": true, "subtitle_color": "white", "zoom": true}'
```

### 4. CLI Flags Reference

| Flag | Default | Description |
| --- | --- | --- |
| `-i`, `--input` | `input.mp4` | Input video file path |
| `-o`, `--output` | `output.mp4` | Output rendered MP4 path |
| `-p`, `--prompt` | `None` | Natural-language editing prompt (prompts interactively if omitted) |
| `--preset` | `None` | Built-in preset (`reels`, `shorts`, `square`, `podcast`, `cinematic`) |
| `--settings-json` | `None` | Explicit JSON settings string (bypasses Ollama) |
| `--ollama-model` | `qwen3.5:4b` | Ollama model for instruction parsing |
| `--whisper-model` | `base` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large`) |
| `--language` | `None` | Optional spoken language code for Whisper (e.g. `en`, `hi`, `es`) |
| `--subtitle-position` | `bottom` | Vertical subtitle alignment (`bottom`, `center`, `top`) |
| `--font` | `Arial` | Subtitle font family |
| `--words-per-caption` | `1` | Words grouped per subtitle event |
| `--no-uppercase` | `false` | Preserve original transcript casing |
| `--no-animate` | `false` | Disable pop-scale ASS animation |
| `--noise-db` | `-25.0` | Silence detection threshold in dB |
| `--min-silence` | `0.3` | Minimum silence duration to cut (seconds) |
| `--silence-padding` | `0.1` | Padding retained around speech cuts (seconds) |
| `--reframe-mode` | `accurate` | `accurate` (Haar + Faster R-CNN) or `fast` (Haar face-only, no PyTorch) |
| `--fast-crop` | `false` | Use static FFmpeg center crop instead of subject tracking |
| `--keep-temp` | `false` | Keep temporary intermediate files |
| `--dry-run` | `false` | Print resolved JSON settings and exit without rendering |

### 5. AI JSON Settings Schema
```json
{
  "duration": null,
  "subtitles": true,
  "subtitle_color": "yellow",
  "remove_silence": false,
  "aspect_ratio": "original",
  "zoom": false,
  "style": "normal"
}
```
- `duration`: positive integer (seconds) or `null`
- `subtitle_color`: `yellow`, `white`, `red`, `green`, `blue`, `pink`
- `aspect_ratio`: `original`, `9:16`, `1:1`, `16:9`
- `style`: `normal`, `cinematic`

### 6. Manual Framing Correction Editor (`fix_ranges.py`)
```bash
# Open interactive Tkinter timeline editor
python fix_ranges.py --source input.mp4 --base smooth_vertical_fixed.mp4

# Headlessly export saved ranges
python fix_ranges.py --source input.mp4 --base smooth_vertical_fixed.mp4 --export --output repaired.mp4
```

---

## Development, Testing & CI

```bash
# Lint with ruff
ruff check src tests

# Run offline unit tests (no FFmpeg/GPU/Ollama required)
pytest -m "not integration" -v

# Run real FFmpeg lavfi integration smoke tests (requires ffmpeg on PATH)
pytest -m integration -v
```

### GitHub Actions Workflows
- **CI (`.github/workflows/ci.yml`)**: Runs `ruff check` and `pytest` across Python `3.10`, `3.11`, and `3.12`.
- **FFmpeg Integration (`.github/workflows/integration.yml`)**: Installs `ffmpeg` and runs end-to-end `lavfi` smoke tests for silence removal, `zoompan` + `cinematic` + ASS filters, and `framing_editor` rendering.
- **Package Build & Release (`.github/workflows/release-build.yml`)**: Builds `sdist` and `wheel`, runs `twine check`, tests CLI installation in a clean environment, and publishes GitHub Releases on `v*` tags.

---

## Troubleshooting

- **`ffmpeg` or `ffprobe` not found**: Ensure FFmpeg is installed and available on your shell `PATH`.
- **Ollama timeout or connection error**: Start Ollama (`ollama serve`), verify `ollama pull qwen3.5:4b`, or pass `--preset` / `--settings-json` to bypass Ollama.
- **Slow reframing or PyTorch install issues**: Pass `--reframe-mode fast` for Haar-only subject tracking without PyTorch, or `--fast-crop` for static FFmpeg center-cropping.
