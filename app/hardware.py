"""Hardware detection and live resource stats (RAM / GPU / VRAM)."""

from __future__ import annotations

from __future__ import annotations

import gc
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

try:
    import psutil
except Exception:  # pragma: no cover - psutil is a base dependency
    psutil = None  # type: ignore


@dataclass
class Hardware:
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    gpu_name: str = ""
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    cuda: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def has_gpu(self) -> bool:
        return bool(self.vram_total_mb)

    def recommended_profile(self) -> str:
        if not self.vram_total_mb or self.vram_total_mb <= 5500:
            return "low"
        return "medium"

    def as_dict(self) -> dict:
        return {
            "ram_total_gb": round(self.ram_total_gb, 1),
            "ram_available_gb": round(self.ram_available_gb, 1),
            "gpu": self.gpu_name or "CPU only",
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "cuda": self.cuda,
            "recommended_profile": self.recommended_profile(),
            "notes": self.notes,
        }


_lock = threading.Lock()
_cached: Hardware | None = None
_cached_at = 0.0
_live_cache: dict = {}
_live_at = 0.0


def _ram() -> tuple[float, float]:
    if psutil is not None:
        mem = psutil.virtual_memory()
        return mem.total / (1024**3), mem.available / (1024**3)
    if sys.platform.startswith("win"):
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return stat.ullTotalPhys / (1024**3), stat.ullAvailPhys / (1024**3)
        except Exception:
            return 0.0, 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            info = {k: int(re.findall(r"\d+", v)[0]) for k, v in
                    (line.split(":", 1) for line in fh if ":" in line)}
        total = info.get("MemTotal", 0) / (1024**2)
        avail = info.get("MemAvailable", info.get("MemFree", 0)) / (1024**2)
        return total, avail
    except Exception:
        return 0.0, 0.0


def _nvidia_smi() -> tuple[str, int, int]:
    """(gpu name, vram total MB, vram free MB) or ('', 0, 0)."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=12,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "", 0, 0
    if not out:
        return "", 0, 0
    first = out.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        return "", 0, 0
    try:
        total = int(float(parts[1]))
        free = int(float(parts[2]))
    except ValueError:
        return "", 0, 0
    return parts[0], total, free


def _pynvml_fallback() -> tuple[str, int, int]:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return str(name), int(mem.total / 1024**2), int(mem.free / 1024**2)
    except Exception:
        return "", 0, 0


def detect(force: bool = False) -> Hardware:
    global _cached, _cached_at
    with _lock:
        if _cached and not force and time.time() - _cached_at < 60:
            return _cached
        hw = Hardware()
        hw.ram_total_gb, hw.ram_available_gb = _ram()
        name, total, free = _nvidia_smi()
        if not name:
            name, total, free = _pynvml_fallback()
        hw.gpu_name, hw.vram_total_mb, hw.vram_free_mb = name, total, free
        hw.cuda = bool(total)
        if not hw.cuda:
            hw.notes.append("No NVIDIA GPU detected - running in CPU-only mode.")
        elif total <= 5500:
            hw.notes.append(
                f"{name} has {total} MB VRAM - LOW profile: SD-Turbo, 512px, CPU offload."
            )
        elif "16" in name.split()[-1] or "GTX 16" in name:
            hw.notes.append("GTX 16xx detected: fp16 can produce black images; fp32 fallback enabled.")
        if hw.ram_total_gb and hw.ram_total_gb < 16:
            hw.notes.append(f"{hw.ram_total_gb:.0f} GB RAM - sequential pipeline enforced.")
        _cached, _cached_at = hw, time.time()
        return hw


def active_profile(override: str = "auto") -> str:
    override = (override or "auto").lower()
    if override in ("low", "medium"):
        return override
    return detect().recommended_profile()


def live_stats() -> dict:
    global _live_cache, _live_at
    now = time.time()
    if _live_cache and now - _live_at < 2.0:
        return _live_cache
    hw = detect()
    total, avail = _ram()
    if hw.cuda:
        _, vram_total, vram_free = _nvidia_smi()
        if not vram_total:
            vram_total, vram_free = hw.vram_total_mb, hw.vram_free_mb
    else:
        vram_total, vram_free = 0, 0
    stats = {
        "ram": {
            "total_gb": round(total, 1),
            "used_gb": round(max(0.0, total - avail), 1),
            "percent": round((1 - avail / total) * 100, 1) if total else 0,
        },
        "vram": {
            "total_mb": vram_total,
            "used_mb": max(0, vram_total - vram_free),
            "percent": round((1 - vram_free / vram_total) * 100, 1) if vram_total else 0,
        },
        "gpu": hw.gpu_name or "CPU only",
        "profile": active_profile(),
    }
    _live_cache, _live_at = stats, now
    return stats


def release_memory() -> None:
    """Drop model refs, collect and empty the CUDA cache.

    torch is only touched if it is already imported - importing it here would
    cost hundreds of MB and slow the whole app down.
    """
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass


def low_memory_warning() -> str:
    hw = detect()
    if hw.ram_available_gb and hw.ram_available_gb < 1.5:
        return f"Only {hw.ram_available_gb:.1f} GB RAM free - pausing briefly to release memory."
    return ""


def wait_for_memory(min_free_gb: float = 0.8, timeout: float = 15.0,
                    log: callable | None = None) -> bool:
    """Soft RAM cap: give the OS a moment to reclaim memory before a heavy step."""
    if psutil is None:
        return True
    say = log or (lambda msg: None)
    deadline = time.time() + max(0.0, timeout)
    released = False
    while True:
        try:
            available = psutil.virtual_memory().available / (1024**3)
        except Exception:
            return True
        if available >= min_free_gb:
            return True
        if time.time() >= deadline:
            say(f"RAM is tight ({available:.1f} GB free) - continuing; pipeline stays sequential.")
            return False
        if not released:
            release_memory()
            released = True
        time.sleep(1.0)
