"""Paths, defaults and locally persisted settings (SQLite, never logged)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROJECTS_DIR = ROOT / "projects"
MUSIC_DIR = ROOT / "music"
STATIC_DIR = Path(__file__).resolve().parent / "static"
DB_PATH = DATA_DIR / "prompttovideo.db"

SECRET_KEYS = ("gemini_key", "hf_token", "pexels_key", "pixabay_key")

ENV_KEYS = {
    "gemini_key": "GEMINI_API_KEY",
    "hf_token": "HF_TOKEN",
    "pexels_key": "PEXELS_API_KEY",
    "pixabay_key": "PIXABAY_API_KEY",
    "ollama_url": "OLLAMA_URL",
    "ollama_model": "OLLAMA_MODEL",
}

DEFAULTS: dict[str, Any] = {
    # provider priority (user editable, comma separated in the UI)
    "llm_priority": ["gemini", "ollama", "huggingface", "local"],
    "image_priority": ["gemini_image", "stock", "local_sd", "http_api", "placeholder"],
    # LLM
    "gemini_model": "gemini-3.5-flash-lite",
    "ollama_url": "http://127.0.0.1:11434",
    "ollama_model": "llama3.2:3b",
    "hf_model": "Qwen/Qwen2.5-7B-Instruct",
    "hf_local_model": "Qwen/Qwen2.5-1.5B-Instruct",
    # images
    "gemini_image_model": "gemini-3.1-flash-image",
    "stock_provider": "auto",  # auto | pexels | pixabay
    "sd_model": "sd-turbo",  # sd-turbo | sd15
    "sd_steps": 0,  # 0 = auto
    "sd_upscale_realesrgan": False,
    "realesrgan_bin": "",
    "http_image_api": "a1111",  # a1111 | comfyui
    "http_image_url": "http://127.0.0.1:7860",
    # TTS
    "tts_engine": "edge",  # edge | piper
    "voice": "en-US-AriaNeural",
    "tts_rate": "+0%",
    "piper_bin": "",
    "piper_model": "",
    # video
    "resolution": "720p",
    "fps": 24,
    "transition": 0.45,
    "use_nvenc": True,
    "burn_subtitles": True,
    "ken_burns": True,
    # music
    "music_enabled": True,
    "music_volume": 0.32,
    "musicgen_enabled": False,
    # hardware
    "profile": "auto",  # auto | low | medium
    "ram_cap_gb": 0,  # 0 = no extra cap (informational guard threshold)
    # experimental
    "enable_browser_provider": False,
    "browser_profile_dir": "",
}


class Settings:
    """Thread-safe key/value settings with in-memory cache."""

    def __init__(self, db_path: Path | str = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cache: dict[str, Any] | None = None
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _load(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        try:
            with self._connect() as conn:
                for row in conn.execute("SELECT key, value FROM settings"):
                    try:
                        values[row["key"]] = json.loads(row["value"])
                    except ValueError:
                        values[row["key"]] = row["value"]
        except sqlite3.Error:
            pass
        merged = dict(DEFAULTS)
        merged.update(values)
        for key, env_name in ENV_KEYS.items():
            if key not in values and os.environ.get(env_name):
                merged[key] = os.environ[env_name]
        return merged

    def all(self) -> dict[str, Any]:
        with self._lock:
            if self._cache is None:
                self._cache = self._load()
            return dict(self._cache)

    def get(self, key: str, default: Any = None) -> Any:
        return self.all().get(key, DEFAULTS.get(key, default))

    def get_int(self, key: str, default: int = 0) -> int:
        try:
            return int(float(self.get(key, default)))
        except (TypeError, ValueError):
            return default

    def get_float(self, key: str, default: float = 0.0) -> float:
        try:
            return float(self.get(key, default))
        except (TypeError, ValueError):
            return default

    def get_bool(self, key: str, default: bool = False) -> bool:
        value = self.get(key, default)
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)

    def secret(self, key: str) -> str:
        value = self.get(key, "") or ""
        return str(value).strip()

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO settings(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, json.dumps(value)),
                )
                conn.commit()
            self._cache = None

    def update(self, mapping: dict[str, Any]) -> None:
        for key, value in mapping.items():
            if value is None:
                with self._lock:
                    with self._connect() as conn:
                        conn.execute("DELETE FROM settings WHERE key=?", (key,))
                        conn.commit()
                continue
            self.set(key, value)

    def public(self) -> dict[str, Any]:
        """All settings, with secrets replaced by a set/unset marker."""
        out = self.all()
        secret_state = {}
        for key in SECRET_KEYS:
            has_value = bool(str(out.get(key, "") or "").strip())
            secret_state[key] = has_value
            out[key] = ""
        out["_secrets_set"] = secret_state
        out["_static"] = {
            "voices": VOICES,
            "languages": LANGUAGE_VOICES,
            "styles": [
                "cinematic",
                "photorealistic",
                "anime",
                "3d render",
                "watercolor",
                "minimal flat illustration",
                "documentary",
                "cyberpunk neon",
            ],
        }
        return out


# Voices offered in the UI (edge-tts neural voices, tiny download per use)
VOICES = [
    {"id": "en-US-AriaNeural", "label": "Aria - US English, female", "lang": "English"},
    {"id": "en-US-GuyNeural", "label": "Guy - US English, male", "lang": "English"},
    {"id": "en-GB-SoniaNeural", "label": "Sonia - UK English, female", "lang": "English"},
    {"id": "en-IN-NeerjaNeural", "label": "Neerja - Indian English, female", "lang": "English"},
    {"id": "hi-IN-SwaraNeural", "label": "Swara - Hindi, female", "lang": "Hindi"},
    {"id": "hi-IN-MadhurNeural", "label": "Madhur - Hindi, male", "lang": "Hindi"},
    {"id": "es-ES-ElviraNeural", "label": "Elvira - Spanish", "lang": "Spanish"},
    {"id": "fr-FR-DeniseNeural", "label": "Denise - French", "lang": "French"},
    {"id": "de-DE-KatjaNeural", "label": "Katja - German", "lang": "German"},
    {"id": "pt-BR-FranciscaNeural", "label": "Francisca - Portuguese (BR)", "lang": "Portuguese"},
    {"id": "ja-JP-NanamiNeural", "label": "Nanami - Japanese", "lang": "Japanese"},
    {"id": "ko-KR-SunHiNeural", "label": "SunHi - Korean", "lang": "Korean"},
    {"id": "zh-CN-XiaoxiaoNeural", "label": "Xiaoxiao - Chinese", "lang": "Chinese"},
    {"id": "ar-EG-SalmaNeural", "label": "Salma - Arabic", "lang": "Arabic"},
    {"id": "ru-RU-SvetlanaNeural", "label": "Svetlana - Russian", "lang": "Russian"},
]

LANGUAGE_VOICES = {
    "English": "en-US-AriaNeural",
    "Hindi": "hi-IN-SwaraNeural",
    "Spanish": "es-ES-ElviraNeural",
    "French": "fr-FR-DeniseNeural",
    "German": "de-DE-KatjaNeural",
    "Portuguese": "pt-BR-FranciscaNeural",
    "Japanese": "ja-JP-NanamiNeural",
    "Korean": "ko-KR-SunHiNeural",
    "Chinese": "zh-CN-XiaoxiaoNeural",
    "Arabic": "ar-EG-SalmaNeural",
    "Russian": "ru-RU-SvetlanaNeural",
}


def ensure_dirs() -> None:
    for path in (DATA_DIR, PROJECTS_DIR, MUSIC_DIR, STATIC_DIR):
        path.mkdir(parents=True, exist_ok=True)


settings = Settings()
