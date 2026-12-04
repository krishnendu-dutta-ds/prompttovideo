"""Background music: local /music folder matched by mood tag, looped + trimmed.

Optional MusicGen-small generation runs only when explicitly enabled and the
profile allows it, then is unloaded immediately.
"""

from __future__ import annotations

import re
import wave
from pathlib import Path

from . import hardware
from .config import Settings
from .utils import CommandError, detect_ffmpeg, probe_duration, read_json, run_cmd

AUDIO_EXT = {".mp3", ".wav", ".ogg", ".m4a", ".flac", ".aac"}
STOPWORDS = {"the", "and", "for", "with", "music", "song", "track", "audio", "loop"}


def _tokens(text: str) -> set[str]:
    return {
        t for t in re.split(r"[^a-z0-9]+", (text or "").lower())
        if len(t) > 2 and t not in STOPWORDS
    }


def list_tracks(music_dir: Path) -> list[Path]:
    if not music_dir.exists():
        return []
    return sorted(
        p for p in music_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXT
    )


def select_track(music_dir: Path, mood: str, style: str, log=lambda msg: None) -> Path | None:
    index = read_json(music_dir / "index.json", {}) or {}
    if isinstance(index, dict):
        for key in (mood, style, "default"):
            target = index.get(str(key).strip().lower()) if key else None
            if target:
                candidate = music_dir / target
                if candidate.exists():
                    log(f"Music: index match '{key}' -> {candidate.name}")
                    return candidate

    tracks = list_tracks(music_dir)
    if not tracks:
        log(f"Music: no tracks in {music_dir} - rendering without music.")
        return None

    wanted = _tokens(f"{mood} {style}")
    best: tuple[int, Path] | None = None
    for track in tracks:
        score = len(wanted & _tokens(track.stem + " " + track.parent.name))
        if best is None or score > best[0]:
            best = (score, track)
    assert best is not None
    log(f"Music: using {best[1].name} (mood match score {best[0]}).")
    return best[1]


def prepare_music(
    track: Path, duration: float, out_path: Path, volume: float = 0.32,
    log=lambda msg: None,
) -> dict:
    """Loop/trim to `duration`, fade in/out, normalise to 44.1k stereo WAV."""
    ff = detect_ffmpeg()
    if not ff.ffmpeg:
        raise CommandError(ff.install_hint, ["ffmpeg"])
    duration = max(1.0, float(duration))
    fade_out_start = max(0.0, duration - 1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            ff.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-stream_loop", "-1", "-i", str(track),
            "-t", f"{duration:.2f}",
            "-af", (
                f"aresample=44100,"
                f"afade=t=in:st=0:d=1.2,"
                f"afade=t=out:st={fade_out_start:.2f}:d=1.4,"
                f"volume={max(0.0, min(1.0, volume)):.2f}"
            ),
            "-ac", "2", "-c:a", "pcm_s16le", str(out_path),
        ],
        timeout=600,
    )
    return {
        "file": str(out_path),
        "source": str(track),
        "title": track.stem,
        "duration": probe_duration(out_path),
        "license": "user-supplied royalty-free track",
    }


def generate_musicgen(
    prompt: str, seconds: float, out_path: Path, log=lambda msg: None
) -> dict:
    """Optional MusicGen-small (10-15s clip, then looped by FFmpeg)."""
    hw = hardware.detect()
    if not hw.has_gpu or hw.vram_free_mb < 2400:
        raise RuntimeError("not enough free VRAM for MusicGen-small")
    try:
        import numpy as np
        import torch
        from transformers import AutoProcessor, MusicgenForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError("install requirements-local.txt for MusicGen") from exc

    model_id = "facebook/musicgen-small"
    log(f"MusicGen: loading {model_id} (10-15s clip, then looped).")
    processor = None
    model = None
    try:
        processor = AutoProcessor.from_pretrained(model_id)
        model = MusicgenForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.float32
        )
        if hw.vram_free_mb >= 3500:
            model.to("cuda")
        model.config.max_length = 512
        inputs = processor(text=[prompt], return_tensors="pt", padding=True)
        max_new = int(min(seconds, 15) * 50)
        with torch.no_grad():
            audio = model.generate(**inputs, max_new_tokens=max_new, do_sample=True, top_k=250)
        sample_rate = model.config.audio_encoder.sampling_rate
        data = audio[0, 0].detach().cpu().numpy()
        pcm = (np.clip(data, -1, 1) * 32767).astype(np.int16)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(2)
            fh.setframerate(sample_rate)
            fh.writeframes(pcm.tobytes())
        return {"file": str(out_path), "source": "musicgen", "title": prompt[:40],
                "license": "generated locally (MusicGen-small, CC-BY-NC)"}
    finally:
        model = None
        processor = None
        hardware.release_memory()


def find_music(
    settings: Settings, mood: str, style: str, duration: float, work_dir: Path,
    profile: str, log=lambda msg: None, enabled: bool | None = None,
) -> dict | None:
    """Resolve the final background-music file for a project (or None)."""
    if enabled is None:
        enabled = settings.get_bool("music_enabled", True)
    if not enabled:
        log("Music: disabled for this project.")
        return None

    out_path = work_dir / "music.wav"

    if settings.get_bool("musicgen_enabled", False) and profile == "medium":
        try:
            clip = work_dir / "musicgen_clip.wav"
            meta = generate_musicgen(
                f"{style}, {mood} background music, instrumental", 12, clip, log
            )
            prepared = prepare_music(
                clip, duration, out_path,
                settings.get_float("music_volume", 0.32), log,
            )
            prepared.update(meta)
            return prepared
        except Exception as exc:  # noqa: BLE001 - always fall back to the folder
            log(f"MusicGen skipped: {exc}")

    track = select_track(settings_dir_music(), mood, style, log)
    if not track:
        return None
    try:
        return prepare_music(track, duration, out_path,
                             settings.get_float("music_volume", 0.32), log)
    except Exception as exc:  # noqa: BLE001
        log(f"Music preparation failed: {exc} - continuing without music.")
        return None


def settings_dir_music() -> Path:
    from .config import MUSIC_DIR

    return MUSIC_DIR
