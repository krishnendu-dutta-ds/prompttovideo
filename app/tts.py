"""Voiceover: edge-tts (default, tiny, online) or Piper (offline, CPU)."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from .config import Settings
from .providers import ProviderError, ProviderUnavailable
from .utils import CommandError, probe_duration, run_cmd


class TTSError(RuntimeError):
    pass


def synthesize_edge(text: str, voice: str, rate: str, out_path: Path) -> None:
    try:
        import edge_tts
    except ImportError as exc:
        raise ProviderUnavailable("edge-tts", "pip install edge-tts") from exc

    async def _run() -> None:
        communicate = edge_tts.Communicate(text, voice=voice, rate=rate or "+0%")
        await communicate.save(str(out_path))

    try:
        asyncio.run(_run())
    except Exception as exc:  # noqa: BLE001 - edge-tts raises many network types
        raise TTSError(f"edge-tts failed: {type(exc).__name__}: {str(exc)[:180]}") from exc


def synthesize_piper(text: str, bin_path: str, model_path: str, out_path: Path) -> None:
    if not bin_path or not model_path:
        raise ProviderUnavailable("piper", "set the Piper binary and model in Settings")
    if not Path(bin_path).exists() or not Path(model_path).exists():
        raise ProviderUnavailable("piper", "Piper binary/model not found on disk")
    cmd = [bin_path, "--model", model_path, "--output_file", str(out_path)]
    try:
        import subprocess

        proc = subprocess.run(
            cmd, input=text, text=True, capture_output=True, timeout=180,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise TTSError(f"piper failed: {exc}") from exc
    if proc.returncode != 0 or not out_path.exists():
        raise TTSError(f"piper exited {proc.returncode}: {(proc.stderr or '')[-200:]}")


def synthesize(
    text: str,
    out_path: Path,
    settings: Settings,
    log=lambda msg: None,
    voice: str | None = None,
    rate: str | None = None,
    engine: str | None = None,
) -> dict:
    """Render one narration line. Returns metadata incl. measured duration."""
    text = " ".join((text or "").split())
    if not text:
        text = "..."
    out_path.parent.mkdir(parents=True, exist_ok=True)
    engine = str(engine or settings.get("tts_engine", "edge")).lower()
    voice = voice or settings.get("voice", "en-US-AriaNeural")
    rate = rate or settings.get("tts_rate", "+0%")
    errors: list[str] = []

    order = [engine] + [e for e in ("edge", "piper") if e != engine]
    for candidate in order:
        try:
            if candidate == "edge":
                synthesize_edge(text, voice, rate, out_path)
                used = {"engine": "edge", "voice": voice}
            elif candidate == "piper":
                synthesize_piper(
                    text,
                    settings.get("piper_bin", ""),
                    settings.get("piper_model", ""),
                    out_path,
                )
                used = {"engine": "piper", "voice": Path(settings.get("piper_model", "")).stem or "piper"}
            else:
                continue
        except ProviderUnavailable as exc:
            errors.append(str(exc))
            continue
        except TTSError as exc:
            errors.append(str(exc))
            log(f"TTS {candidate} failed: {str(exc)[:140]}")
            continue
        if not out_path.exists() or out_path.stat().st_size < 512:
            errors.append(f"{candidate}: produced no audio")
            continue
        duration = probe_duration(out_path)
        if duration <= 0.05:
            errors.append(f"{candidate}: unreadable audio")
            continue
        used["provider"] = candidate
        used["duration"] = round(duration, 3)
        used["text"] = text
        return used
    raise TTSError("; ".join(errors) or "no TTS engine available")


def write_silence(out_path: Path, duration: float) -> None:
    """Last-resort audio so a muted video can still be produced."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            _ffmpeg(), "-y", "-f", "lavfi", "-i",
            f"anullsrc=channel_layout=stereo:sample_rate=44100",
            "-t", f"{max(0.5, duration):.2f}", "-c:a", "libmp3lame", "-q:a", "6",
            str(out_path),
        ],
        timeout=120,
    )


def _ffmpeg() -> str:
    from .utils import detect_ffmpeg

    ff = detect_ffmpeg()
    if not ff.ffmpeg:
        raise CommandError(ff.install_hint, ["ffmpeg"])
    return ff.ffmpeg


def available_engines(settings: Settings) -> dict:
    return {
        "edge": importlib_ok("edge_tts"),
        "piper": bool(settings.get("piper_bin") and Path(str(settings.get("piper_bin"))).exists()),
        "ffmpeg": shutil.which("ffmpeg") is not None,
    }


def importlib_ok(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None
