# Prompt Video Editor

An AI prompt-driven local video editing tool powered by **Ollama**, **OpenAI Whisper**, **FFmpeg**, **OpenCV**, and **PyTorch**.

## Features

- **Natural-Language Editing Commands**: Parses prompts via local Ollama (`qwen3.5:4b`) into structured editing settings (`duration`, `subtitles`, `subtitle_color`, `remove_silence`, `aspect_ratio`, `zoom`, `style`).
- **Automatic Silence Removal**: Detects dead air with FFmpeg `silencedetect` and trims silent segments with configurable thresholds and padding.
- **Animated Whisper Captions**: Transcribes speech with word-level timestamps and renders styled `.ass` subtitles scaled to the output resolution.
- **Smart Subject-Tracking Reframe (`9:16` & `1:1`)**: Shot-aware scene-cut detection, OpenCV Haar face detection, and `torchvision` Faster R-CNN person tracking (with CUDA, Apple Silicon MPS, and CPU support) integrated directly into `main.py` (or pass `--fast-crop` for static FFmpeg center-crop).
- **Dynamic Zoom & Cinematic Style**: Supports subtle `zoom` motion and `cinematic` color grading/vignette effects via prompt instructions.
- **Manual Framing Repair GUI**: Unified `fix_ranges.py` Tkinter timeline editor and `--export` CLI to fine-tune pan/hold crops and re-render repaired sections.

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
python main.py --input input.mp4 --output output.mp4 --prompt "Make a 30s vertical reel with yellow subtitles, cinematic look, and remove pauses"
```

Useful options:

```bash
python main.py --help
python main.py --prompt "30s vertical reel, white captions" --dry-run
python main.py -i clip.mp4 -o reel.mp4 --fast-crop --words-per-caption 3 --whisper-model small
```

### Standalone Tools

- **Silence detection preview:** `python test_silence.py`
- **Smart vertical reframing:** `python test_reframe_smooth.py`
- **Manual framing correction GUI/CLI:**
  ```bash
  python fix_ranges.py --source input.mp4 --base smooth_vertical_fixed.mp4
  python fix_ranges.py --source input.mp4 --base smooth_vertical_fixed.mp4 --export --output repaired.mp4
  ```

## Running Tests

```bash
pytest
```
