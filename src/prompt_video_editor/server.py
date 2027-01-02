"""FastAPI web server and REST API for Prompt Video Editor Studio UI."""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from prompt_video_editor.media import probe_video_info
from prompt_video_editor.parser import (
    ASPECT_RATIOS,
    DEFAULT_OLLAMA_MODEL,
    PRESETS,
    STYLES,
    SUBTITLE_COLORS,
    EditSettings,
    get_preset_settings,
    parse_instruction,
    validate_settings,
)
from prompt_video_editor.pipeline import REFRAME_MODES, PipelineOptions, run_pipeline
from prompt_video_editor.subtitles import SUBTITLE_POSITIONS, sanitize_font_name

WEB_DIR = Path(__file__).resolve().parent / "web"
ALLOWED_UPLOAD_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
DEFAULT_MAX_UPLOAD_BYTES = 500 * 1024 * 1024


class ParseRequest(BaseModel):
    """Request payload for /api/parse."""

    prompt: str | None = None
    preset: str | None = None
    ollama_model: str = DEFAULT_OLLAMA_MODEL


class CreateJobRequest(BaseModel):
    """Request payload for /api/jobs."""

    file_id: str
    settings: dict[str, Any] = Field(default_factory=dict)
    whisper_model: str = "base"
    whisper_language: str | None = None
    subtitle_position: str = "bottom"
    font_name: str = "Arial"
    words_per_caption: int = Field(default=1, ge=1, le=10)
    uppercase: bool = True
    animate_captions: bool = True
    noise_db: float = -25.0
    min_silence: float = Field(default=0.3, ge=0.05)
    silence_padding: float = Field(default=0.10, ge=0.0)
    reframe_mode: str = "accurate"
    fast_crop: bool = False


@dataclass
class JobRecord:
    """In-memory status record for a background rendering job."""

    job_id: str
    file_id: str
    source_name: str
    settings: EditSettings
    status: str = "queued"
    stage: str = "Queued"
    logs: list[str] = field(default_factory=list)
    error: str | None = None
    output_file_id: str | None = None
    output_filename: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize job status for JSON API responses."""
        return {
            "job_id": self.job_id,
            "file_id": self.file_id,
            "source_name": self.source_name,
            "settings": self.settings.to_dict(),
            "status": self.status,
            "stage": self.stage,
            "logs": list(self.logs),
            "error": self.error,
            "output_file_id": self.output_file_id,
            "output_filename": self.output_filename,
            "output_url": (
                f"/api/files/{self.output_file_id}" if self.output_file_id else None
            ),
            "created_at": self.created_at,
        }


class _LogStream(io.TextIOBase):
    """Thread-safe stream capturing stdout lines into a single JobRecord."""

    def __init__(self, job: JobRecord, lock: threading.Lock) -> None:
        self._job = job
        self._lock = lock
        self._buffer = ""

    def append_line(self, line: str) -> None:
        cleaned = line.strip()
        if not cleaned:
            return
        with self._lock:
            self._job.logs.append(cleaned)
            self._update_stage(cleaned)

    def write(self, s: str) -> int:
        self._buffer += s
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self.append_line(line)
        return len(s)

    def flush(self) -> None:
        if self._buffer:
            self.append_line(self._buffer)
            self._buffer = ""

    def _update_stage(self, line: str) -> None:
        lower = line.lower()
        if "pause" in lower or "silent" in lower:
            self._job.stage = "Removing Silence"
        elif "refram" in lower or "scene" in lower or "analyzing" in lower:
            self._job.stage = "Smart Reframing"
        elif "whisper" in lower or "transcrib" in lower or "caption" in lower:
            self._job.stage = "Generating Captions"
        elif "rendering" in lower:
            self._job.stage = "Rendering MP4"
        elif "completed" in lower:
            self._job.stage = "Completed"


class _ThreadLogRouter(io.TextIOBase):
    """Routes writes from registered worker threads to their isolated _LogStream."""

    def __init__(self, fallback: Any) -> None:
        self._fallback = fallback
        self._sinks: dict[int, _LogStream] = {}
        self._lock = threading.Lock()

    def register(self, tid: int, stream: _LogStream) -> None:
        with self._lock:
            self._sinks[tid] = stream

    def unregister(self, tid: int) -> None:
        with self._lock:
            self._sinks.pop(tid, None)

    def has_active(self) -> bool:
        with self._lock:
            return bool(self._sinks)

    def write(self, s: str) -> int:
        tid = threading.get_ident()
        with self._lock:
            sink = self._sinks.get(tid)
        if sink is not None:
            return sink.write(s)
        return self._fallback.write(s)

    def flush(self) -> None:
        tid = threading.get_ident()
        with self._lock:
            sink = self._sinks.get(tid)
        if sink is not None:
            sink.flush()
        else:
            self._fallback.flush()


_STREAM_LOCK = threading.Lock()
_STDOUT_ROUTER: _ThreadLogRouter | None = None
_STDERR_ROUTER: _ThreadLogRouter | None = None
_ORIG_STDOUT: Any = None
_ORIG_STDERR: Any = None


@contextmanager
def _capture_thread_logs(stream: _LogStream) -> Iterator[None]:
    """Capture stdout/stderr for the current thread only without cross-job interleaving."""
    global _STDOUT_ROUTER, _STDERR_ROUTER, _ORIG_STDOUT, _ORIG_STDERR
    tid = threading.get_ident()
    with _STREAM_LOCK:
        if _STDOUT_ROUTER is None:
            _ORIG_STDOUT = sys.stdout
            _ORIG_STDERR = sys.stderr
            _STDOUT_ROUTER = _ThreadLogRouter(_ORIG_STDOUT)
            _STDERR_ROUTER = _ThreadLogRouter(_ORIG_STDERR)
            sys.stdout = _STDOUT_ROUTER
            sys.stderr = _STDERR_ROUTER
        assert _STDOUT_ROUTER is not None and _STDERR_ROUTER is not None
        _STDOUT_ROUTER.register(tid, stream)
        _STDERR_ROUTER.register(tid, stream)
    try:
        yield
    finally:
        stream.flush()
        with _STREAM_LOCK:
            if _STDOUT_ROUTER is not None and _STDERR_ROUTER is not None:
                _STDOUT_ROUTER.unregister(tid)
                _STDERR_ROUTER.unregister(tid)
                if not _STDOUT_ROUTER.has_active() and not _STDERR_ROUTER.has_active():
                    sys.stdout = _ORIG_STDOUT
                    sys.stderr = _ORIG_STDERR
                    _STDOUT_ROUTER = None
                    _STDERR_ROUTER = None


def _detect_torch_accelerator() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "unavailable"


def create_app(
    workspace_dir: str | Path | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create and configure the FastAPI studio application."""
    auto_workspace = workspace_dir is None
    root = (
        Path(workspace_dir)
        if workspace_dir is not None
        else Path(tempfile.mkdtemp(prefix="pve_studio_"))
    )
    uploads_dir = root / "uploads"
    outputs_dir = root / "outputs"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Iterator[None]:
        try:
            yield
        finally:
            if auto_workspace:
                shutil.rmtree(root, ignore_errors=True)

    app = FastAPI(title="Prompt Video Editor Studio", version="0.3.0", lifespan=lifespan)
    lock = threading.Lock()
    files_index: dict[str, dict[str, Any]] = {}
    jobs_index: dict[str, JobRecord] = {}

    if (WEB_DIR / "static").is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = WEB_DIR / "index.html"
        if not html_path.is_file():
            raise HTTPException(status_code=404, detail="Studio UI assets not found.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "capabilities": {
                "ffmpeg": shutil.which("ffmpeg") is not None,
                "ffprobe": shutil.which("ffprobe") is not None,
                "ollama": shutil.which("ollama") is not None,
                "torch_device": _detect_torch_accelerator(),
            },
            "limits": {
                "max_upload_bytes": max_upload_bytes,
                "allowed_extensions": sorted(ALLOWED_UPLOAD_EXTENSIONS),
            },
            "options": {
                "presets": {k: v.to_dict() for k, v in PRESETS.items()},
                "aspect_ratios": list(ASPECT_RATIOS),
                "subtitle_colors": list(SUBTITLE_COLORS),
                "styles": list(STYLES),
                "subtitle_positions": list(SUBTITLE_POSITIONS),
                "reframe_modes": list(REFRAME_MODES),
                "whisper_models": ["tiny", "base", "small", "medium", "large"],
            },
        }

    @app.post("/api/parse")
    def parse_prompt(payload: ParseRequest) -> dict[str, Any]:
        try:
            if payload.preset:
                settings = get_preset_settings(payload.preset)
                source = f"preset:{payload.preset}"
            elif payload.prompt and payload.prompt.strip():
                settings = parse_instruction(
                    payload.prompt,
                    model=payload.ollama_model,
                )
                source = f"ollama:{payload.ollama_model}"
            else:
                raise ValueError("Provide either 'prompt' or 'preset'.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {"settings": settings.to_dict(), "source": source}

    @app.post("/api/upload")
    async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
        original_name = Path(file.filename or "clip.mp4").name
        suffix = Path(original_name).suffix.lower() or ".mp4"
        if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file extension {suffix!r}. Allowed: {allowed}.",
            )

        file_id = uuid.uuid4().hex[:12]
        dest = uploads_dir / f"{file_id}{suffix}"

        size_bytes = 0
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size_bytes += len(chunk)
                if size_bytes > max_upload_bytes:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded file exceeds limit of {max_upload_bytes} bytes.",
                    )
                out.write(chunk)

        if size_bytes == 0:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        metadata: dict[str, Any] | None = None
        probe_error: str | None = None
        try:
            info = probe_video_info(dest)
            metadata = {
                "width": info.width,
                "height": info.height,
                "duration": round(info.duration, 2),
                "has_audio": info.has_audio,
                "fps": round(info.fps, 3),
            }
        except Exception as exc:
            probe_error = str(exc)

        record = {
            "file_id": file_id,
            "filename": original_name,
            "path": dest,
            "size_bytes": size_bytes,
            "metadata": metadata,
            "probe_error": probe_error,
            "url": f"/api/files/{file_id}",
        }
        with lock:
            files_index[file_id] = record

        return {k: v for k, v in record.items() if k != "path"}

    @app.get("/api/files/{file_id}")
    def get_file(file_id: str) -> FileResponse:
        with lock:
            record = files_index.get(file_id)
        if not record:
            raise HTTPException(status_code=404, detail="File not found.")
        path = Path(record["path"])
        if not path.is_file():
            raise HTTPException(status_code=404, detail="File missing from disk.")
        return FileResponse(
            path=path,
            filename=record["filename"],
            media_type="video/mp4",
        )

    @app.post("/api/jobs")
    def create_job(payload: CreateJobRequest) -> dict[str, Any]:
        with lock:
            source_record = files_index.get(payload.file_id)
        if not source_record:
            raise HTTPException(status_code=404, detail="Uploaded file_id not found.")

        try:
            settings = validate_settings(payload.settings)
            safe_font = sanitize_font_name(payload.font_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if payload.subtitle_position not in SUBTITLE_POSITIONS:
            raise HTTPException(status_code=400, detail="Invalid subtitle_position.")
        if payload.reframe_mode not in REFRAME_MODES:
            raise HTTPException(status_code=400, detail="Invalid reframe_mode.")

        job_id = uuid.uuid4().hex[:12]
        output_id = uuid.uuid4().hex[:12]
        stem = Path(source_record["filename"]).stem
        output_name = f"{stem}_edited_{job_id[:6]}.mp4"
        output_path = outputs_dir / f"{output_id}.mp4"

        job = JobRecord(
            job_id=job_id,
            file_id=payload.file_id,
            source_name=source_record["filename"],
            settings=settings,
        )
        with lock:
            jobs_index[job_id] = job

        options = PipelineOptions(
            whisper_model=payload.whisper_model,
            noise_db=payload.noise_db,
            min_silence=payload.min_silence,
            silence_padding=payload.silence_padding,
            font_name=safe_font,
            uppercase=payload.uppercase,
            words_per_caption=payload.words_per_caption,
            animate_captions=payload.animate_captions,
            subtitle_position=payload.subtitle_position,
            whisper_language=payload.whisper_language or None,
            reframe_mode=payload.reframe_mode,
            fast_crop=payload.fast_crop,
        )

        def worker() -> None:
            with lock:
                job.status = "running"
                job.stage = "Preparing"
            stream = _LogStream(job, lock)
            try:
                with _capture_thread_logs(stream):
                    run_pipeline(
                        input_path=source_record["path"],
                        output_path=output_path,
                        settings=settings,
                        options=options,
                    )
                with lock:
                    files_index[output_id] = {
                        "file_id": output_id,
                        "filename": output_name,
                        "path": output_path,
                        "size_bytes": output_path.stat().st_size if output_path.is_file() else 0,
                        "url": f"/api/files/{output_id}",
                    }
                    job.output_file_id = output_id
                    job.output_filename = output_name
                    job.status = "completed"
                    job.stage = "Completed"
            except Exception as exc:
                stream.flush()
                with lock:
                    job.status = "failed"
                    job.stage = "Failed"
                    job.error = str(exc)
                    job.logs.append(f"ERROR: {exc}")

        threading.Thread(target=worker, daemon=True).start()
        return job.to_dict()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        with lock:
            job = jobs_index.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found.")
            return job.to_dict()

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        with lock:
            items = [j.to_dict() for j in reversed(list(jobs_index.values()))]
        return {"jobs": items}

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for starting the Studio web server."""
    parser = argparse.ArgumentParser(
        prog="prompt-video-editor-ui",
        description="Start the Prompt Video Editor Studio web UI server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--workspace",
        default=None,
        help="Optional directory for uploaded/rendered session files.",
    )
    parser.add_argument(
        "--max-upload-mb",
        type=int,
        default=500,
        help="Maximum upload size in MB (default: 500).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Start the Uvicorn web server."""
    import uvicorn

    args = build_arg_parser().parse_args(argv)
    app = create_app(
        workspace_dir=args.workspace,
        max_upload_bytes=max(1, args.max_upload_mb) * 1024 * 1024,
    )
    print(f"Prompt Video Editor Studio running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
