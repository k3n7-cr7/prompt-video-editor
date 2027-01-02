# Changelog

All notable changes to **Prompt Video Editor** are documented in this file.

## [0.3.0] - 2027-01-01
### Added
- **PromptCut Studio Web UI & FastAPI Backend (`serve.py`, `server.py`, `web/`):**
  - Neo-editorial light studio interface with marquee banner, hinged clapperboard dropzone, live style/caption preview, visual creator font picker (10 fonts + custom), interactive multi-track timeline (`V1`, `A1`, `T1`, `FX`), and background render queue.
  - REST API endpoints (`/api/health`, `/api/parse`, `/api/upload`, `/api/files/{file_id}`, `/api/jobs`, `/api/jobs/{job_id}`) and `prompt-video-editor-ui` console script.
- Deterministic CLI presets (`--preset reels|shorts|square|podcast|cinematic`) and `--settings-json` mode bypassing Ollama.
- Whisper `--language` and `--subtitle-position` (`bottom`, `center`, `top`) options.
- `--reframe-mode fast` (Haar face-only tracking without PyTorch) and FFmpeg stderr capture in `reframe.py`.
- Real FFmpeg `lavfi` integration smoke tests (`tests/test_ffmpeg_integration.py`).
- Multi-version GitHub Actions CI (`ruff` + Python 3.10–3.12 matrix), FFmpeg integration workflow, package build/release workflow, and Dependabot configuration (ignoring OpenCV 5.x major bumps).
- Comprehensive `README.md` documentation and `prompt-video-editor-fix` console script.

## [0.2.0] - 2027-01-01
### Added
- Modular `src/prompt_video_editor/` package structure, `pyproject.toml`, `requirements.txt`, and `pytest` unit test suite.
- `argparse` CLI (`--input`, `--output`, `--prompt`, `--dry-run`, `--keep-temp`, `--fast-crop`) with temp directory cleanup.
- Hardened Ollama JSON extraction and enum validation (`zoom`, `style`).
- Automatic `ffprobe` resolution detection for `aspect_ratio="original"` subtitles and graceful audio-less handling.
- Consolidated `reframe.py` (supporting `9:16` and `1:1`, `duration` limits, Apple Silicon MPS acceleration, and `cap.grab()` frame-skip optimization) and integrated smart reframing + `zoompan` + `cinematic` filters into `pipeline.py`.
- Unified `framing_editor.py` merging `fix_ranges.py` and `fix_ranges_v2.py` with portable `-filter_complex_script` rendering.

## [0.1.0] - 2027-01-01
### Added
- Initial Day 1 AI video editor prototype (`main.py`, `remove_silence.py`, reframing prototypes, and Tkinter framing repair tool).
