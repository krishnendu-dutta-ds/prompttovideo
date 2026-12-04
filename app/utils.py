"""Small shared helpers: env loading, JSON repair, subprocess wrappers, FFmpeg probe."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("prompttovideo")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)


# --------------------------------------------------------------------------- env
def load_env(path: Path | str | None = None) -> None:
    """Tiny .env loader (KEY=VALUE, # comments, optional quotes)."""
    env_path = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            if key.startswith("export "):
                key = key[7:].strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


# --------------------------------------------------------------------------- json
class CommandError(RuntimeError):
    def __init__(self, message: str, cmd: list[str] | None = None, stderr: str = ""):
        super().__init__(message)
        self.cmd = cmd or []
        self.stderr = stderr


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


def strip_code_fences(text: str) -> str:
    text = (text or "").strip()
    fence = re.search(r"```(?:json|JSON)?\s*(.*?)```", text, re.S)
    if fence:
        return fence.group(1).strip()
    return text


def _extract_outer(text: str) -> str:
    """Return the first balanced {...} or [...] block."""
    start = None
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            break
    if start is None:
        return text
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def json_loads_lenient(text: str) -> Any:
    """Parse model output that is *almost* JSON (fences, prose, trailing commas)."""
    if isinstance(text, (dict, list)):
        return text
    raw = strip_code_fences(str(text))
    candidates = [raw, _extract_outer(raw)]
    fixed = _extract_outer(raw)
    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
    fixed = fixed.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'")
    candidates += [fixed, re.sub(r",\s*([}\]])", r"\1", raw)]
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (ValueError, TypeError):
            continue
    raise ValueError("response was not valid JSON")


# --------------------------------------------------------------------------- io
def run_cmd(
    cmd: list[str], timeout: float | None = 1800, cwd: str | Path | None = None
) -> subprocess.CompletedProcess:
    """Run a command, capture output, raise CommandError with a useful tail."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise CommandError(f"Command not found: {cmd[0]}", cmd) from exc
    except subprocess.TimeoutExpired as exc:
        raise CommandError(f"Command timed out after {timeout}s: {cmd[0]}", cmd) from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-1500:]
        raise CommandError(
            f"{Path(cmd[0]).name} failed (exit {proc.returncode})", cmd, tail
        )
    return proc


def download(url: str, dest: Path, headers: dict | None = None, timeout: float = 60) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": "PromptToVideo/1.0", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if not data:
        raise OSError(f"empty download from {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def safe_join(base: Path, relative: str) -> Path:
    candidate = (base / relative).resolve()
    base_resolved = base.resolve()
    if base_resolved != candidate and base_resolved not in candidate.parents:
        raise ValueError("path escapes project directory")
    return candidate


def human_bytes(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num) < 1024 or unit == "GB":
            return f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} GB"


# --------------------------------------------------------------------------- ffmpeg
@dataclass
class FF:
    ffmpeg: str | None = None
    ffprobe: str | None = None
    has_nvenc: bool = False
    nvenc_usable: bool = False
    has_libass: bool = False
    version: str = ""
    checked_at: float = field(default=0.0)

    @property
    def ready(self) -> bool:
        return bool(self.ffmpeg and self.ffprobe)

    @property
    def install_hint(self) -> str:
        return (
            "FFmpeg was not found. Install it and re-open the terminal:\n"
            "  Windows: winget install Gyan.FFmpeg\n"
            "  Ubuntu/Debian: sudo apt install ffmpeg\n"
            "  macOS: brew install ffmpeg\n"
            "Then restart PromptToVideo."
        )


_ff_lock = threading.Lock()
_ff_cache: FF = FF()


def _find_binary(name: str) -> str | None:
    local = Path(__file__).resolve().parent.parent / "bin"
    for cand in (local / name, local / f"{name}.exe"):
        if cand.exists():
            return str(cand)
    return shutil.which(name)


def detect_ffmpeg(force: bool = False, probe_encoders: bool = True) -> FF:
    global _ff_cache
    with _ff_lock:
        # A missing FFmpeg is re-checked quickly: the user may be installing it
        # right now, and we want the banner to disappear without a restart.
        ttl = 120 if _ff_cache.ready else 10
        if not force and _ff_cache.checked_at and time.time() - _ff_cache.checked_at < ttl:
            return _ff_cache
        ff = FF(checked_at=time.time())
        ff.ffmpeg = _find_binary("ffmpeg")
        ff.ffprobe = _find_binary("ffprobe")
        if ff.ffmpeg:
            try:
                res = subprocess.run(
                    [ff.ffmpeg, "-version"], capture_output=True, text=True, timeout=15
                )
                ff.version = (res.stdout or "").splitlines()[0][:120] if res.stdout else ""
            except (OSError, subprocess.SubprocessError):
                ff.ffmpeg = None
        if ff.ffmpeg and probe_encoders:
            try:
                enc = subprocess.run(
                    [ff.ffmpeg, "-hide_banner", "-encoders"],
                    capture_output=True,
                    text=True,
                    timeout=25,
                ).stdout
                ff.has_nvenc = "h264_nvenc" in enc
                filters = subprocess.run(
                    [ff.ffmpeg, "-hide_banner", "-filters"],
                    capture_output=True,
                    text=True,
                    timeout=25,
                ).stdout
                ff.has_libass = bool(re.search(r"^\s*\S+\s+subtitles\s", filters, re.M))
            except (OSError, subprocess.SubprocessError):
                pass
            if ff.has_nvenc:
                ff.nvenc_usable = _nvenc_works(ff.ffmpeg)
        _ff_cache = ff
        return ff


def _nvenc_works(ffmpeg: str) -> bool:
    """NVENc can be compiled in but unusable (old driver / no GPU). One-frame test."""
    try:
        res = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                "-i", "color=c=black:s=128x72:d=0.1", "-frames:v", "1",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=25,
            text=True,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def ffmpeg_bin() -> str:
    ff = detect_ffmpeg()
    if not ff.ffmpeg:
        raise CommandError(ff.install_hint, ["ffmpeg"])
    return ff.ffmpeg


def ffprobe_bin() -> str:
    ff = detect_ffmpeg()
    if not ff.ffprobe:
        raise CommandError(ff.install_hint, ["ffprobe"])
    return ff.ffprobe


def probe_duration(path: str | Path) -> float:
    """Media duration in seconds (0.0 when unreadable)."""
    probe = _find_binary("ffprobe")
    if not probe:
        return 0.0
    try:
        out = subprocess.run(
            [
                probe, "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        return round(float(out), 3) if out else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def escape_filter_path(path: str | Path) -> str:
    """Escape a path for use inside an ffmpeg filter argument."""
    p = str(Path(path).resolve()).replace("\\", "/")
    p = p.replace(":", r"\:")
    p = p.replace("'", r"\'")
    p = p.replace("[", r"\[").replace("]", r"\]")
    p = p.replace(",", r"\,").replace(";", r"\;")
    return p


# --------------------------------------------------------------------------- image
def image_stats(path: str | Path) -> tuple[float, float]:
    """Mean and stddev of luminance (0-255). Cheap black-frame detector."""
    from PIL import Image, ImageStat

    with Image.open(path) as img:
        gray = img.convert("L")
        if gray.width > 256:
            gray = gray.resize((256, max(1, int(256 * gray.height / gray.width))))
        stat = ImageStat.Stat(gray)
        return float(stat.mean[0]), float(stat.stddev[0])


def image_is_black(path: str | Path, max_mean: float = 3.0, max_std: float = 6.0) -> bool:
    """True when an image is (near) uniformly black - the GTX16xx fp16 bug."""
    try:
        mean, std = image_stats(path)
    except (OSError, ValueError):
        return True
    return mean <= max_mean and std <= max_std


def http_json(
    url: str,
    payload: dict | None = None,
    headers: dict | None = None,
    method: str | None = None,
    timeout: float = 120,
) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "PromptToVideo/1.0",
            **(headers or {}),
        },
        method=method or ("POST" if data else "GET"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    return json.loads(body) if body else {}


def url_query(url: str, **params: Any) -> str:
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}{urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})}"
