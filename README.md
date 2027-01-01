# Prompt Video Editor

An AI prompt-driven local video editing tool powered by **Ollama**, **OpenAI Whisper**, **FFmpeg**, **OpenCV**, and **PyTorch**.

## Features

- **Natural-Language Editing Commands**: Parses prompts via local Ollama (`qwen3.5:4b`) into structured editing settings (`duration`, `subtitles`, `subtitle_color`, `remove_silence`, `aspect_ratio`, `zoom`, `style`).
- **Automatic Silence Removal**: Detects dead air with FFmpeg `silencedetect` and trims silent segments with configurable thresholds and padding.
- **Animated Whisper Captions**: Transcribes speech with word-level timestamps and renders styled `.ass` subtitles scaled to the output resolution.
- **Aspect Ratio Conversion & Smart Reframing**:
  - Core CLI supports `original`, `9:16`, `1:1`, and `16:9` via FFmpeg.
  - Standalone subject-tracking reframers (`test_reframe_smooth.py`, `test_reframe_v2.py`) use scene-cut detection, OpenCV Haar face detection, and `torchvision` Faster R-CNN person tracking.
- **Manual Framing Repair GUI**: `fix_ranges.py` / `fix_ranges_v2.py` provide a Tkinter timeline editor to fine-tune pan/hold crops and re-render repaired sections.

## Prerequisites

1. **Python 3.10+**
2. **FFmpeg & FFprobe** on `PATH` (e.g., `brew install ffmpeg` on macOS)
3. **Ollama** installed and running with `qwen3.5:4b` pulled:
   ```bash
   ollama pull qwen3.5:4b
   ```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Usage

Run via the installed CLI or `main.py`:

```bash
python main.py --input input.mp4 --output output.mp4 --prompt "Make a 30s vertical reel with yellow subtitles and remove pauses"
```

Useful options:

```bash
python main.py --help
python main.py --prompt "30s vertical reel, white captions" --dry-run
python main.py -i clip.mp4 -o reel.mp4 --words-per-caption 3 --whisper-model small
```

### Standalone Tools

- **Silence detection preview:** `python test_silence.py`
- **Smart vertical reframing (V3):** `python test_reframe_smooth.py`
- **Manual framing correction GUI:** `python fix_ranges.py` (or `--export`)

## Running Tests

```bash
pytest
```
