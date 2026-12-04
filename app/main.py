"""FastAPI application: REST + Server-Sent Events for live progress."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import tempfile
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, hardware, llm
from .config import LANGUAGE_VOICES, STATIC_DIR, ensure_dirs, settings
from .pipeline import get_manager
from .utils import detect_ffmpeg, load_env, log, safe_join

DURATION_OPTIONS = [10, 30, 60]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_env()
    ensure_dirs()
    manager = get_manager()
    ff = detect_ffmpeg()
    if not ff.ready:
        log.warning(ff.install_hint)
    else:
        log.info(
            "FFmpeg ok (%s), nvenc=%s, subtitles=%s",
            ff.version[:40], ff.nvenc_usable, ff.has_libass,
        )
    hw = hardware.detect()
    log.info(
        "Hardware: %.0f GB RAM, %s%s -> profile %s",
        hw.ram_total_gb, hw.gpu_name or "CPU only",
        f" ({hw.vram_total_mb} MB VRAM)" if hw.has_gpu else "",
        hardware.active_profile(),
    )
    log.info("Loaded %d existing project(s).", len(manager.jobs))
    yield


app = FastAPI(title="PromptToVideo", version="1.0.0", lifespan=lifespan)


class CreateProject(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    duration_sec: float = 30
    aspect: str = "16:9"
    language: str = "English"
    voice: str = ""
    style: str = "cinematic"
    music: bool = True
    profile: str = "auto"
    auto_run: bool = True
    resolution: str = "720p"
    fps: int = 24
    transition: float = 0.45

    model_config = {"extra": "ignore"}


# --------------------------------------------------------------------------- utils
def _job_or_404(project_id: str):
    manager = get_manager()
    job = manager.get(project_id)
    if not job:
        raise HTTPException(status_code=404, detail="Project not found")
    return job


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _file_response(path: Path, request: Request) -> Response:
    media = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if media.startswith("text/") or media in ("application/json",):
        media += "; charset=utf-8"
    size = path.stat().st_size
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
    range_header = request.headers.get("range")
    if range_header and range_header.startswith("bytes="):
        spec = range_header[6:].split(",")[0]
        start_s, _, end_s = spec.partition("-")
        try:
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else size - 1
        except ValueError:
            start, end = 0, size - 1
        start = max(0, min(start, size - 1))
        end = max(start, min(end, size - 1))
        length = end - start + 1
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        headers["Content-Length"] = str(length)

        def stream():
            with open(path, "rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(262144, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk

        return StreamingResponse(stream(), status_code=206, media_type=media, headers=headers)
    return FileResponse(path, media_type=media, headers=headers)


# --------------------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>PromptToVideo</h1><p>UI files missing.</p>", status_code=500)
    return HTMLResponse(page.read_text(encoding="utf-8"))


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --------------------------------------------------------------------------- system
@app.get("/api/system")
def system_status() -> dict:
    hw = hardware.detect()
    ff = detect_ffmpeg()
    manager = get_manager()
    queued = len([j for j in manager.jobs.values() if j.status == "queued"])
    return {
        "hardware": hw.as_dict(),
        "live": hardware.live_stats(),
        "ffmpeg": {
            "ready": ff.ready,
            "nvenc": ff.nvenc_usable,
            "subtitles": ff.has_libass,
            "version": ff.version,
            "hint": None if ff.ready else ff.install_hint,
        },
        "active_profile": hardware.active_profile(settings.get("profile", "auto")),
        "queued": queued,
        "music_tracks": len(list(config.MUSIC_DIR.glob("*"))) if config.MUSIC_DIR.exists() else 0,
    }


# --------------------------------------------------------------------------- settings
@app.get("/api/settings")
def get_settings() -> dict:
    return settings.public()


@app.post("/api/settings")
def update_settings(payload: dict = Body(...)) -> dict:
    allowed = set(config.DEFAULTS) | {"gemini_key", "hf_token", "pexels_key", "pixabay_key"}
    updates: dict[str, Any] = {}
    for key, value in payload.items():
        if key not in allowed:
            continue
        if key in config.SECRET_KEYS:
            if value is None:
                updates[key] = None  # explicit clear
            elif isinstance(value, str) and value.strip():
                updates[key] = value.strip()  # never logged
            continue
        updates[key] = value
    if updates:
        settings.update(updates)
        log.info("Settings updated: %s", ", ".join(sorted(updates)))
    return {"ok": True, "settings": settings.public()}


@app.post("/api/settings/test")
def test_connection(payload: dict = Body(...)) -> dict:
    target = str(payload.get("target", "")).lower()
    # Accept not-yet-saved values so "Test" works before "Save settings".
    overrides = {
        key: value.strip()
        for key, value in payload.items()
        if key in ("gemini_key", "hf_token", "pexels_key", "pixabay_key", "gemini_model",
                   "gemini_image_model", "ollama_url", "ollama_model", "hf_model")
        and isinstance(value, str) and value.strip()
    }
    result = llm.test_provider(settings, target, overrides=overrides)
    result["target"] = target
    return result


# --------------------------------------------------------------------------- projects
@app.get("/api/projects")
def list_projects() -> dict:
    return {"projects": get_manager().list()}


@app.post("/api/projects")
def create_project(payload: CreateProject) -> dict:
    data = payload.model_dump()
    data["prompt"] = " ".join(data["prompt"].split())
    data["duration_sec"] = max(5.0, min(900.0, float(data["duration_sec"])))
    if data["aspect"] not in ("16:9", "9:16", "1:1"):
        raise HTTPException(400, "aspect must be 16:9, 9:16 or 1:1")
    if data["profile"] not in ("auto", "low", "medium"):
        raise HTTPException(400, "profile must be auto, low or medium")
    if data["resolution"] not in ("720p", "1080p"):
        raise HTTPException(400, "resolution must be 720p or 1080p")
    data["fps"] = 24 if int(data.get("fps") or 24) not in (24, 30) else int(data["fps"])
    if not data["voice"]:
        data["voice"] = LANGUAGE_VOICES.get(data["language"], "en-US-AriaNeural")
    data["review"] = not data["auto_run"]
    job = get_manager().create(data)
    return {"id": job.id, "project": job.snapshot()}


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> dict:
    return _job_or_404(project_id).snapshot()


@app.post("/api/projects/{project_id}/run")
def run_project(project_id: str, payload: dict = Body(default={})) -> dict:
    job = _job_or_404(project_id)
    force = payload.get("force")
    if force in ("all", True):
        job.request.update({"_force_script": True, "_force_images": True,
                            "_force_audio": True, "_force_render": True, "_force_music": True})
    elif force == "render":
        job.request["_force_render"] = True
    elif force == "images":
        job.request["_force_images"] = True
    elif force == "audio":
        job.request["_force_audio"] = True
    if job.status == "running":
        raise HTTPException(409, "Job is already running")
    get_manager().enqueue(project_id)
    return {"ok": True, "status": job.status}


@app.post("/api/projects/{project_id}/cancel")
def cancel_project(project_id: str) -> dict:
    _job_or_404(project_id)
    get_manager().cancel(project_id)
    return {"ok": True}


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str) -> dict:
    _job_or_404(project_id)
    get_manager().delete(project_id)
    return {"ok": True}


@app.post("/api/projects/{project_id}/duplicate")
def duplicate_project(project_id: str) -> dict:
    _job_or_404(project_id)
    job = get_manager().duplicate(project_id)
    if not job:
        raise HTTPException(500, "Could not duplicate project")
    return {"id": job.id}


@app.post("/api/projects/{project_id}/script/generate")
def generate_script(project_id: str) -> dict:
    job = _job_or_404(project_id)
    if job.status == "running":
        raise HTTPException(409, "Wait for the current job to finish")
    get_manager().generate_script_only(project_id)
    return {"ok": True}


@app.put("/api/projects/{project_id}/script")
def update_script(project_id: str, payload: dict = Body(...)) -> dict:
    _job_or_404(project_id)
    job = get_manager().update_script(project_id, payload)
    if not job:
        raise HTTPException(400, "Script needs at least one scene with narration")
    return {"ok": True, "project": job.snapshot()}


@app.post("/api/projects/{project_id}/scenes/{scene_id}/image")
def regenerate_scene_image(project_id: str, scene_id: int) -> dict:
    job = _job_or_404(project_id)
    if job.status == "running":
        raise HTTPException(409, "Wait for the current job to finish")
    if not get_manager().regenerate_image(project_id, scene_id):
        raise HTTPException(400, "Scene not found or script missing")
    return {"ok": True}


# --------------------------------------------------------------------------- events
@app.get("/api/projects/{project_id}/events")
async def project_events(project_id: str, request: Request) -> StreamingResponse:
    job = _job_or_404(project_id)

    async def stream():
        seq = 0
        yield _sse("state", job.snapshot())
        last_ping = time.time()
        while True:
            if await request.is_disconnected():
                break
            events, seq = job.events_after(seq)
            for event in events:
                yield _sse(event["type"], event["data"])
            if job.status in ("done", "error", "cancelled") and not events:
                yield _sse("end", {"status": job.status})
                break
            if time.time() - last_ping > 15:
                yield ": ping\n\n"
                last_ping = time.time()
            await asyncio.sleep(0.35)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --------------------------------------------------------------------------- files
@app.get("/api/projects/{project_id}/file/{rel_path:path}")
def project_file(project_id: str, rel_path: str, request: Request) -> Response:
    job = _job_or_404(project_id)
    try:
        path = safe_join(job.dir, rel_path)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not path.exists() or not path.is_file():
        raise HTTPException(404, "File not found")
    return _file_response(path, request)


@app.get("/api/projects/{project_id}/assets.zip")
def download_assets(project_id: str):
    job = _job_or_404(project_id)
    tmp_dir = config.DATA_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, path_str = tempfile.mkstemp(suffix=".zip", dir=str(tmp_dir))
    Path(path_str).unlink(missing_ok=True)
    archive_path = Path(path_str)
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("script.json", "keywords.txt", "subtitles.srt", "metadata.json"):
            src = job.dir / name
            if src.exists():
                zf.write(src, arcname=name)
        for sub in ("images", "audio"):
            folder = job.dir / sub
            if not folder.exists():
                continue
            for item in sorted(folder.iterdir()):
                if item.is_file() and item.suffix.lower() in (".png", ".jpg", ".mp3", ".wav", ".json"):
                    zf.write(item, arcname=f"{sub}/{item.name}")
    headers = {"Content-Disposition": f'attachment; filename="prompttovideo-{project_id}-assets.zip"'}
    from starlette.background import BackgroundTask

    return FileResponse(
        archive_path,
        media_type="application/zip",
        headers=headers,
        background=BackgroundTask(lambda: archive_path.unlink(missing_ok=True)),
    )


# --------------------------------------------------------------------------- misc
@app.get("/api/heartbeat")
def heartbeat() -> dict:
    return {"ok": True, "time": time.time()}


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)
