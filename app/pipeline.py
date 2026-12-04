"""Sequential job pipeline: script -> images -> voice -> music -> render.

One worker thread, one heavy model at a time, every artifact written to disk
immediately so a crash/failure can resume without redoing finished scenes.
"""

from __future__ import annotations

import queue
import shutil
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from . import hardware, images, llm, music, planning, render, scriptgen, tts
from .config import PROJECTS_DIR, Settings, settings as global_settings
from .utils import atomic_write_json, image_is_black, read_json

STAGES = [
    ("script", "Writing script", 8),
    ("images", "Generating images", 33),
    ("voice", "Recording voiceover", 20),
    ("music", "Preparing music", 4),
    ("render", "Rendering video", 35),
]
STAGE_LABELS = {key: label for key, label, _ in STAGES}
STAGE_BASE = {}
_acc = 0
for _key, _label, _weight in STAGES:
    STAGE_BASE[_key] = _acc
    _acc += _weight

PROVIDER_LABELS = {
    "gemini": "Gemini",
    "gemini_image": "Gemini images",
    "ollama": "Ollama",
    "huggingface": "Hugging Face",
    "local": "local model",
    "stock": "stock photos",
    "local_sd": "local Stable Diffusion",
    "http_api": "ComfyUI/A1111",
    "browser_session": "browser session (experimental)",
    "placeholder": "placeholder cards",
    "edge": "edge-tts",
    "piper": "Piper",
}

class JobCancelled(RuntimeError):
    pass


class Job:
    def __init__(self, project_id: str, request: dict, directory: Path):
        self.id = project_id
        self.request = dict(request or {})
        self.dir = directory
        self.status = "ready"
        self.stage = "idle"
        self.progress = 0.0
        self.message = ""
        self.error = ""
        self.profile = str(self.request.get("profile") or "auto")
        self.script: dict | None = None
        self.meta: dict = {}
        self.created_at = time.time()
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.active_provider = ""
        self.logs: deque = deque(maxlen=300)
        self.events: deque = deque(maxlen=800)
        self.seq = 0
        self.cancel_flag = threading.Event()
        self.lock = threading.RLock()
        self._last_state_emit = 0.0
        self.mode = str(self.request.get("_mode") or "full")
        self.scene_id = self.request.get("_scene_id")
        # one-shot force flags for the current run only (never persisted)
        self.force: dict[str, bool] = {}

    # ------------------------------------------------------------------ logging
    def log(self, msg: str, level: str = "info") -> None:
        entry = {"t": time.strftime("%H:%M:%S"), "msg": str(msg), "level": level}
        with self.lock:
            self.logs.append(entry)
            self.seq += 1
            self.events.append({"seq": self.seq, "type": "log", "data": entry})
            self.message = str(msg)

    def toast(self, msg: str, level: str = "info") -> None:
        entry = {"msg": str(msg), "level": level}
        with self.lock:
            self.seq += 1
            self.events.append({"seq": self.seq, "type": "toast", "data": entry})
        if level != "info":
            self.log(msg, level)

    def emit(self, kind: str, data: Any) -> None:
        with self.lock:
            self.seq += 1
            self.events.append({"seq": self.seq, "type": kind, "data": data})

    # ------------------------------------------------------------------ progress
    def set_stage(self, key: str) -> None:
        with self.lock:
            self.stage = key
            self.progress = float(STAGE_BASE.get(key, 0))
            self.message = STAGE_LABELS.get(key, key)
        self.emit_state(force=True)
        self.persist()

    def set_fraction(self, fraction: float) -> None:
        fraction = max(0.0, min(1.0, fraction))
        weight = next((w for k, _l, w in STAGES if k == self.stage), 0)
        with self.lock:
            self.progress = round(STAGE_BASE.get(self.stage, 0) + weight * fraction, 1)
        self.emit_state()

    # ------------------------------------------------------------------ persist
    def snapshot(self, include_logs: bool = True) -> dict:
        with self.lock:
            assets = self._assets()
            data = {
                "id": self.id,
                "request": self.request,
                "status": self.status,
                "stage": self.stage,
                "stage_label": STAGE_LABELS.get(self.stage, "Idle"),
                "progress": round(self.progress, 1),
                "message": self.message,
                "error": self.error,
                "profile": self.profile,
                "provider": self.active_provider,
                "script": self.script,
                "meta": self.meta,
                "assets": assets,
                "created_at": self.created_at,
                "finished_at": self.finished_at,
            }
            if include_logs:
                data["logs"] = list(self.logs)[-150:]
            return data

    def _assets(self) -> dict:
        def url(rel: str) -> str:
            return f"/api/projects/{self.id}/file/{rel}"

        out: dict[str, Any] = {"images": []}
        for name, key in (
            ("final.mp4", "video"),
            ("script.json", "script_json"),
            ("keywords.txt", "keywords"),
            ("subtitles.srt", "srt"),
            ("metadata.json", "metadata"),
            ("music.wav", "music"),
        ):
            if (self.dir / name).exists():
                out[key] = url(name)
        img_dir = self.dir / "images"
        if img_dir.exists():
            out["images"] = [url(f"images/{p.name}") for p in sorted(img_dir.glob("*.png"))]
        audio_dir = self.dir / "audio"
        if audio_dir.exists():
            out["audio"] = [url(f"audio/{p.name}") for p in sorted(audio_dir.glob("*.mp3"))]
        return out

    def emit_state(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_state_emit < 0.35:
            return
        self._last_state_emit = now
        self.emit("state", self.snapshot())

    def persist(self) -> None:
        atomic_write_json(
            self.dir / "state.json",
            {
                "id": self.id,
                "request": self.request,
                "status": self.status,
                "stage": self.stage,
                "progress": self.progress,
                "error": self.error,
                "profile": self.profile,
                "script": self.script,
                "meta": self.meta,
                "created_at": self.created_at,
                "finished_at": self.finished_at,
                "updated_at": time.time(),
            },
        )

    def events_after(self, seq: int) -> tuple[list[dict], int]:
        with self.lock:
            events = [e for e in self.events if e["seq"] > seq]
            return events, (events[-1]["seq"] if events else seq)

    def check_cancel(self) -> None:
        if self.cancel_flag.is_set():
            raise JobCancelled()


class JobManager:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or global_settings
        self.jobs: dict[str, Job] = {}
        self.queue: queue.Queue[str] = queue.Queue()
        self.lock = threading.RLock()
        self._load_existing()
        self.worker = threading.Thread(target=self._loop, name="p2v-worker", daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------ storage
    def _load_existing(self) -> None:
        PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        for directory in sorted(PROJECTS_DIR.iterdir()):
            if not directory.is_dir():
                continue
            state = read_json(directory / "state.json", None)
            if not isinstance(state, dict):
                continue
            job = Job(directory.name, state.get("request") or {}, directory)
            job.script = state.get("script")
            job.meta = state.get("meta") or {}
            job.progress = float(state.get("progress") or 0)
            job.profile = state.get("profile") or job.profile
            job.error = state.get("error") or ""
            job.created_at = float(state.get("created_at") or directory.stat().st_mtime)
            status = state.get("status") or "interrupted"
            if status in ("running", "queued"):
                status = "interrupted"
                job.log("App restarted during this job - press Render to resume.", "warn")
            job.status = status
            if status == "done" and not (directory / "final.mp4").exists():
                job.status = "interrupted"
            self.jobs[job.id] = job

    def list(self) -> list[dict]:
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)
        out = []
        for job in jobs:
            snap = job.snapshot(include_logs=False)
            snap["title"] = (job.script or {}).get("title") or job.request.get("prompt", "")[:70]
            snap["prompt"] = job.request.get("prompt", "")
            snap["thumbnail"] = (snap["assets"].get("images") or [None])[0]
            snap.pop("script", None)
            out.append(snap)
        return out

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    # ------------------------------------------------------------------ create
    def create(self, request: dict) -> Job:
        project_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        directory = PROJECTS_DIR / project_id
        for sub in ("images", "audio", "clips"):
            (directory / sub).mkdir(parents=True, exist_ok=True)
        request = dict(request)
        request.pop("_mode", None)
        job = Job(project_id, request, directory)
        job.status = "ready" if not request.get("auto_run", True) else "queued"
        job.progress = 0.0
        job.log("Project created.")
        job.persist()
        with self.lock:
            self.jobs[project_id] = job
        if job.status == "queued":
            self.queue.put(project_id)
        return job

    def enqueue(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        job.cancel_flag.clear()
        job.meta.pop("subs_burned", None)
        job.status = "queued"
        job.error = ""
        job.persist()
        job.emit_state(force=True)
        self.queue.put(job_id)
        return True

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        job.cancel_flag.set()
        job.log("Cancel requested - finishing the current step.", "warn")
        return True

    def delete(self, job_id: str) -> bool:
        job = self.jobs.pop(job_id, None)
        if not job:
            return False
        job.cancel_flag.set()
        shutil.rmtree(job.dir, ignore_errors=True)
        return True

    def duplicate(self, job_id: str) -> Job | None:
        source = self.jobs.get(job_id)
        if not source:
            return None
        new_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        target = PROJECTS_DIR / new_id
        try:
            shutil.copytree(source.dir, target)
            for name in ("final.mp4", "clips", "music.wav", "voice.m4a", "final_audio.m4a"):
                path = target / name
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                elif path.exists():
                    path.unlink()
        except OSError as exc:
            source.log(f"Duplicate failed: {exc}", "error")
            return None
        job = Job(new_id, dict(source.request), target)
        job.script = source.script
        job.meta = dict(source.meta)
        job.status = "ready"
        job.log("Duplicated from " + job_id)
        job.persist()
        with self.lock:
            self.jobs[new_id] = job
        return job

    def update_script(self, job_id: str, script: dict) -> Job | None:
        job = self.jobs.get(job_id)
        if not job:
            return None
        scenes = script.get("scenes") or []
        cleaned = []
        for i, scene in enumerate(scenes, start=1):
            narration = str(scene.get("narration") or "").strip()
            if not narration:
                continue
            try:
                dur = float(scene.get("duration_sec") or 0)
            except (TypeError, ValueError):
                dur = 0
            cleaned.append(
                {
                    "id": i,
                    "narration": narration,
                    "image_prompt": str(scene.get("image_prompt") or narration).strip(),
                    "keywords": [str(k) for k in (scene.get("keywords") or [])][:8],
                    "duration_sec": round(max(1.0, dur), 2),
                }
            )
        if not cleaned:
            return None
        script["scenes"] = cleaned
        job.script = script
        atomic_write_json(job.dir / "script.json", script)
        atomic_write_json(
            job.dir / "updated.json", {"at": time.time(), "note": "script edited by user"}
        )
        for sub in ("audio", "clips"):
            shutil.rmtree(job.dir / sub, ignore_errors=True)
            (job.dir / sub).mkdir(parents=True, exist_ok=True)
        for name in ("final.mp4", "voice.m4a", "final_audio.m4a", "subtitles.srt", "music.wav"):
            (job.dir / name).unlink(missing_ok=True)
        job.status = "ready"
        job.progress = 0
        job.error = ""
        job.log("Script edited - cached audio/clips cleared, ready to render.")
        job.persist()
        job.emit_state(force=True)
        return job

    def regenerate_image(self, job_id: str, scene_id: int) -> bool:
        job = self.jobs.get(job_id)
        if not job or not job.script:
            return False
        job.request.update({"_mode": "image", "_scene_id": scene_id})
        job.mode = "image"
        job.scene_id = scene_id
        job.cancel_flag.clear()
        job.status = "queued"
        job.error = ""
        job.persist()
        job.emit_state(force=True)
        self.queue.put(job_id)
        return True

    def generate_script_only(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        if job.status == "running":
            return False
        job.request.update({"_mode": "script", "_force_script": True})
        job.mode = "script"
        job.cancel_flag.clear()
        job.status = "queued"
        job.error = ""
        job.persist()
        job.emit_state(force=True)
        self.queue.put(job_id)
        return True

    # ------------------------------------------------------------------ worker
    def _loop(self) -> None:
        while True:
            try:
                job_id = self.queue.get()
            except Exception:  # pragma: no cover
                continue
            job = self.jobs.get(job_id)
            if not job or job.status != "queued":
                self.queue.task_done()
                continue
            try:
                self._run(job)
            except JobCancelled:
                job.status = "cancelled"
                job.log("Job cancelled.", "warn")
                job.emit_state(force=True)
                job.persist()
            except Exception as exc:  # noqa: BLE001 - one job must never kill the worker
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                job.log(job.error, "error")
                job.emit_state(force=True)
                job.persist()
            finally:
                hardware.release_memory()
                job.mode = "full"

    def _run(self, job: Job) -> None:
        job.status = "running"
        job.started_at = time.time()
        job.finished_at = None
        job.error = ""
        job.progress = 0.0
        # Force flags are consumed once, then dropped so a later resume does not
        # redo work that is already on disk.
        force_map = {
            "_force_script": "script",
            "_force_images": "images",
            "_force_audio": "audio",
            "_force_music": "music",
            "_force_render": "render",
        }
        job.force = {name: bool(job.request.pop(key, False)) for key, name in force_map.items()}
        job.emit_state(force=True)
        job.persist()

        hw = hardware.detect()
        profile = hardware.active_profile(job.request.get("profile") or self.settings.get("profile", "auto"))
        job.profile = profile
        job.log(
            f"Hardware: {hw.ram_total_gb:.0f} GB RAM, {hw.gpu_name or 'CPU only'}"
            f"{f', {hw.vram_total_mb} MB VRAM' if hw.has_gpu else ''} -> {profile.upper()} profile."
        )
        for note in hw.notes:
            job.log(note, "warn")

        if job.mode == "image":
            self._regenerate(job)
            return
        if job.mode == "script":
            self._stage_script(job)
            job.status = "ready"
            job.stage = "idle"
            job.progress = 0.0
            job.message = "Script ready for review"
            job.mode = "full"
            job.request.pop("_mode", None)
            job.emit_state(force=True)
            job.persist()
            return

        self._stage_script(job)
        self._stage_images(job)
        self._stage_voice(job)
        self._stage_music(job)
        self._stage_render(job)

        job.status = "done"
        job.progress = 100.0
        job.stage = "done"
        job.message = "Video ready"
        job.finished_at = time.time()
        elapsed = (job.finished_at - (job.started_at or time.time())) / 60
        job.log(f"Finished in {elapsed:.1f} min -> {job.dir / 'final.mp4'}")
        job.emit_state(force=True)
        job.persist()

    # ------------------------------------------------------------------ stages
    def _stage_script(self, job: Job) -> None:
        job.set_stage("script")
        path = job.dir / "script.json"
        existing = read_json(path, None)
        if isinstance(existing, dict) and existing.get("scenes") and not job.force.get("script"):
            job.script = existing
            job.log("Resume: reusing existing script.json.")
            job.set_fraction(1.0)
            return

        req = job.request
        duration = float(req.get("duration_sec") or 30)
        language = str(req.get("language") or "English")
        style = str(req.get("style") or "cinematic")
        job.log(f"LLM chain: {', '.join(llm.build_chain(self.settings).names())}")
        chain = llm.build_chain(self.settings, log=job.log)

        def on_switch(_old: str, new: str) -> None:
            label = PROVIDER_LABELS.get(new, new)
            job.active_provider = label
            job.toast(f"Switched to {label}", "warn")

        script = scriptgen.generate_script(
            prompt=str(req.get("prompt") or "A short cinematic story."),
            duration=duration,
            language=language,
            style=style,
            chain=chain,
            profile=job.profile,
            log=job.log,
            on_switch=on_switch,
        )
        script["duration_sec"] = duration
        job.script = script
        job.active_provider = PROVIDER_LABELS.get(chain.last_provider or "", chain.last_provider or "")
        atomic_write_json(path, script)
        (job.dir / "keywords.txt").write_text(scriptgen.keywords_text(script), encoding="utf-8")
        job.set_fraction(1.0)
        job.persist()

    def _stage_images(self, job: Job) -> None:
        job.set_stage("images")
        assert job.script
        scenes = job.script["scenes"]
        aspect = str(job.request.get("aspect") or "16:9")
        style = str(job.request.get("style") or "cinematic")
        img_dir = job.dir / "images"
        img_dir.mkdir(exist_ok=True)
        job.log(f"Image chain: {', '.join(images.build_chain(self.settings).names())}")
        metas: list[dict] = []

        for index, scene in enumerate(scenes):
            job.check_cancel()
            hardware.wait_for_memory(0.8, 12, log=job.log)
            hardware.release_memory()
            scene_id = int(scene["id"])
            out_path = img_dir / f"{scene_id:02d}.png"
            meta_path = img_dir / f"{scene_id:02d}.json"
            cached = read_json(meta_path, None)

            if out_path.exists() and not job.force.get("images"):
                if not image_is_black(out_path):
                    if isinstance(cached, dict):
                        metas.append(cached)
                    else:
                        metas.append({"provider": "cached", "file": out_path.name})
                    job.log(f"Scene {scene_id}: reusing image on disk.")
                    job.set_fraction((index + 1) / len(scenes))
                    continue
                job.log(f"Scene {scene_id}: cached image is black - regenerating.", "warn")

            job.log(f"Scene {scene_id}/{len(scenes)}: generating image...")

            def on_switch(_old: str, new: str) -> None:
                label = PROVIDER_LABELS.get(new, new)
                job.active_provider = label
                job.toast(f"Switched to {label}", "warn")

            meta = images.generate_scene_image(
                scene=scene,
                script=job.script,
                style=style,
                aspect=aspect,
                out_path=out_path,
                settings=self.settings,
                log=job.log,
                on_switch=on_switch,
            )
            meta.update({"scene_id": scene_id, "prompt": scene.get("image_prompt", "")})
            realesrgan_bin = str(self.settings.get("realesrgan_bin") or "")
            if (
                self.settings.get_bool("sd_upscale_realesrgan", False)
                and realesrgan_bin
                and meta.get("provider") != "placeholder"
            ):
                if images.upscale_with_realesrgan(out_path, realesrgan_bin, job.log):
                    meta["upscaled"] = "realesrgan"
                    job.log(f"Scene {scene_id}: Real-ESRGAN upscale applied.")
            atomic_write_json(meta_path, meta)
            job.active_provider = PROVIDER_LABELS.get(meta.get("provider", ""), meta.get("provider", ""))
            job.log(f"Scene {scene_id}: image via {meta.get('provider')}.")
            # a new image invalidates its rendered clip and the final video
            (job.dir / "clips" / f"{scene_id:02d}.mp4").unlink(missing_ok=True)
            (job.dir / "final.mp4").unlink(missing_ok=True)
            metas.append(meta)
            job.set_fraction((index + 1) / len(scenes))
            job.meta["images"] = metas
            job.persist()

        job.meta["images"] = metas
        job.persist()

    def _stage_voice(self, job: Job) -> None:
        job.set_stage("voice")
        assert job.script
        scenes = job.script["scenes"]
        audio_dir = job.dir / "audio"
        audio_dir.mkdir(exist_ok=True)
        voice = str(job.request.get("voice") or self.settings.get("voice", "en-US-AriaNeural"))
        engine = str(job.request.get("tts_engine") or self.settings.get("tts_engine", "edge"))
        rate = str(self.settings.get("tts_rate", "+0%"))
        transition = float(job.request.get("transition") or self.settings.get_float("transition", 0.45))
        lengths: list[float] = []
        files: list[Path] = []

        for index, scene in enumerate(scenes):
            job.check_cancel()
            scene_id = int(scene["id"])
            out_path = audio_dir / f"{scene_id:02d}.mp3"
            cached = read_json(audio_dir / f"{scene_id:02d}.json", None)
            duration = 0.0
            if out_path.exists():
                duration = float((cached or {}).get("duration") or 0)
                if duration <= 0:
                    from .utils import probe_duration

                    duration = probe_duration(out_path)
            if out_path.exists() and duration > 0.05 and not job.force.get("audio"):
                job.log(f"Scene {scene_id}: reusing voiceover ({duration:.1f}s).")
            else:
                job.log(f"Scene {scene_id}/{len(scenes)}: synthesizing voice ({engine})...")
                try:
                    meta = tts.synthesize(
                        scene["narration"], out_path, self.settings, job.log,
                        voice=voice, rate=rate, engine=engine,
                    )
                    duration = float(meta.get("duration") or 0)
                    atomic_write_json(audio_dir / f"{scene_id:02d}.json", meta)
                except Exception as exc:  # noqa: BLE001 - keep the video moving
                    job.log(
                        f"Scene {scene_id}: TTS unavailable ({str(exc)[:140]}). "
                        "Using silence for this scene.",
                        "warn",
                    )
                    planned = float(scene.get("duration_sec") or 5)
                    try:
                        tts.write_silence(out_path, planned)
                        duration = planned
                    except Exception as silent_exc:  # noqa: BLE001
                        raise RuntimeError(
                            f"No voiceover and FFmpeg could not create silence ({silent_exc}). "
                            f"Install FFmpeg to continue."
                        ) from silent_exc
            lengths.append(max(0.6, duration))
            files.append(out_path)
            job.set_fraction((index + 1) / len(scenes))

        durations = planning.fit_audio_durations(scenes, lengths)
        for scene, dur in zip(scenes, durations):
            scene["duration_sec"] = dur
        job.script["scenes"] = scenes
        job.meta["audio"] = {
            "engine": engine,
            "voice": voice,
            "total": planning.timeline_total(durations, transition),
        }
        atomic_write_json(job.dir / "script.json", job.script)
        (job.dir / "keywords.txt").write_text(scriptgen.keywords_text(job.script), encoding="utf-8")
        srt = planning.build_srt(scenes, transition)
        (job.dir / "subtitles.srt").write_text(srt, encoding="utf-8")
        job.log(
            f"Voice ready: {sum(lengths):.1f}s narration across {len(scenes)} scenes "
            f"(timeline {job.meta['audio']['total']:.1f}s)."
        )
        job.persist()

    def _stage_music(self, job: Job) -> None:
        job.set_stage("music")
        assert job.script
        transition = float(job.request.get("transition") or self.settings.get_float("transition", 0.45))
        durations = [float(s["duration_sec"]) for s in job.script["scenes"]]
        total = planning.timeline_total(durations, transition)
        existing = job.dir / "music.wav"
        if existing.exists() and not job.force.get("music"):
            job.meta["music"] = job.meta.get("music") or {"file": "music.wav", "source": "cached"}
            job.log("Resume: reusing music.wav.")
            job.set_fraction(1.0)
            return
        meta = music.find_music(
            self.settings,
            mood=str(job.script.get("mood", "")),
            style=str(job.script.get("music_style", "")),
            duration=total,
            work_dir=job.dir,
            profile=job.profile,
            log=job.log,
            enabled=job.request.get("music"),
        )
        job.meta["music"] = meta or {"disabled": True}
        job.set_fraction(1.0)
        job.persist()

    def _stage_render(self, job: Job) -> None:
        job.set_stage("render")
        assert job.script
        req = job.request
        resolution = str(req.get("resolution") or self.settings.get("resolution", "720p"))
        width, height = render.RESOLUTIONS.get(resolution, render.RESOLUTIONS["720p"])
        if str(req.get("aspect")) == "9:16":
            width, height = height, width
        fps = int(req.get("fps") or self.settings.get_int("fps", 24))
        transition = float(req.get("transition") or self.settings.get_float("transition", 0.45))
        use_nvenc = self.settings.get_bool("use_nvenc", True)
        ken_burns = self.settings.get_bool("ken_burns", True)
        burn = self.settings.get_bool("burn_subtitles", True)

        renderer = render.Renderer(width, height, fps, use_nvenc, ken_burns, log=job.log)
        scenes = job.script["scenes"]
        clips_dir = job.dir / "clips"
        clips_dir.mkdir(exist_ok=True)
        clips: list[Path] = []
        force = bool(job.force.get("render"))

        for index, scene in enumerate(scenes):
            job.check_cancel()
            hardware.wait_for_memory(0.8, 12, log=job.log)
            scene_id = int(scene["id"])
            image_path = job.dir / "images" / f"{scene_id:02d}.png"
            if not image_path.exists():
                raise RuntimeError(f"Scene {scene_id} has no image - resume will regenerate it.")
            clip_path = clips_dir / f"{scene_id:02d}.mp4"
            duration = float(scene["duration_sec"])
            if clip_path.exists() and not force:
                job.log(f"Scene {scene_id}: reusing rendered clip.")
            else:
                job.log(f"Scene {scene_id}/{len(scenes)}: rendering {duration:.1f}s clip...")
                renderer.render_clip(image_path, clip_path, duration, variant=scene_id - 1)
            clips.append(clip_path)
            job.set_fraction(0.55 * (index + 1) / len(scenes))

        job.check_cancel()
        video_path = job.dir / "video_only.mp4"
        if video_path.exists():
            video_path.unlink()
        renderer.concat(clips, video_path, transition, job.dir)
        job.set_fraction(0.66)

        durations = [float(s["duration_sec"]) for s in scenes]
        timeline = planning.compute_timeline(durations, transition)
        total = timeline[-1]["end"] if timeline else 0.0
        starts = [slot["start"] for slot in timeline]
        audio_files = [job.dir / "audio" / f"{int(s['id']):02d}.mp3" for s in scenes]
        missing = [str(p) for p in audio_files if not p.exists()]
        if missing:
            raise RuntimeError(f"Missing voiceover files: {', '.join(missing[:3])}")

        voice_path = job.dir / "voice.m4a"
        job.log("Laying narration on the timeline...")
        renderer.build_voice_track(audio_files, starts, total, voice_path)
        job.set_fraction(0.75)

        audio_path = job.dir / "final_audio.m4a"
        music_meta = job.meta.get("music") or {}
        music_file = job.dir / "music.wav"
        if music_file.exists() and not music_meta.get("disabled"):
            job.log("Mixing background music with ducking...")
            renderer.mix_music(
                voice_path, music_file, total, audio_path,
                self.settings.get_float("music_volume", 0.32),
            )
        else:
            audio_path = voice_path
        job.set_fraction(0.82)

        srt_path = job.dir / "subtitles.srt"
        if not burn:
            srt_path = None
            job.log("Subtitle burning disabled in Settings; SRT kept alongside.")
        out_path = job.dir / "final.mp4"
        out_path.unlink(missing_ok=True)
        job.log("Muxing final video...")
        subs_burned = renderer.finalize(video_path, audio_path, srt_path, out_path)
        job.set_fraction(0.97)
        job.meta["render"] = {
            "width": width,
            "height": height,
            "fps": fps,
            "transition": transition,
            "encoder": "h264_nvenc" if renderer.use_nvenc else "libx264",
            "subs_burned": subs_burned,
            "duration": total,
        }
        job.meta["providers"] = {
            "llm": job.meta.get("providers", {}).get("llm"),
            "images": sorted({m.get("provider", "?") for m in job.meta.get("images", [])}),
            "tts": job.meta.get("audio", {}).get("engine"),
            "music": (job.meta.get("music") or {}).get("source", "none"),
        }
        atomic_write_json(job.dir / "metadata.json", job.meta)
        try:
            video_path.unlink(missing_ok=True)
        except OSError:
            pass
        job.log(f"final.mp4 written ({out_path.stat().st_size / 1024**2:.1f} MB).")

        requested = float(job.request.get("duration_sec") or 0)
        if not estimation_ok(total, requested):
            job.log(
                f"Note: final length {total:.0f}s differs from the {requested:.0f}s request "
                "(narration length takes priority).",
                "warn",
            )
        job.set_fraction(1.0)

    def _regenerate(self, job: Job) -> None:
        assert job.script
        scene_id = int(job.scene_id or 0)
        scene = next((s for s in job.script["scenes"] if int(s["id"]) == scene_id), None)
        if not scene:
            raise RuntimeError(f"Scene {scene_id} not found")
        job.set_stage("images")
        job.progress = 5
        aspect = str(job.request.get("aspect") or "16:9")
        style = str(job.request.get("style") or "cinematic")
        out_path = job.dir / "images" / f"{scene_id:02d}.png"
        meta = images.generate_scene_image(
            scene=scene, script=job.script, style=style, aspect=aspect,
            out_path=out_path, settings=self.settings, log=job.log,
        )
        meta.update({"scene_id": scene_id, "prompt": scene.get("image_prompt", "")})
        atomic_write_json(job.dir / "images" / f"{scene_id:02d}.json", meta)
        clip = job.dir / "clips" / f"{scene_id:02d}.mp4"
        clip.unlink(missing_ok=True)
        (job.dir / "final.mp4").unlink(missing_ok=True)
        job.status = "ready"
        job.progress = 0
        job.stage = "idle"
        job.message = f"Scene {scene_id} image regenerated"
        job.request.pop("_mode", None)
        job.request.pop("_scene_id", None)
        job.mode = "full"
        job.emit_state(force=True)
        job.persist()


def estimation_ok(actual: float, expected: float, tolerance: float = 0.10) -> bool:
    if expected <= 0:
        return True
    return abs(actual - expected) <= expected * tolerance


manager: JobManager | None = None


def get_manager() -> JobManager:
    global manager
    if manager is None:
        manager = JobManager()
    return manager
