"""LLM providers: Gemini (default), Ollama, Hugging Face router, tiny local model.

Every provider has the same `complete(system, prompt, ...) -> str` interface so
they can be swapped by the priority list in Settings.
"""

from __future__ import annotations

import json
import urllib.error
from typing import Any

from . import hardware
from .config import SECRET_KEYS, Settings
from .providers import ProviderChain, ProviderError, ProviderUnavailable
from .utils import http_json, url_query

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
HF_ROUTER = "https://router.huggingface.co/v1/chat/completions"
# Free keys often get "model not available" (404), "high demand" (503) or per-model
# quota (429) on one model while another works, so try these before giving up.
GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash")


def _classify_http(provider: str, status: int, body: str) -> ProviderError:
    quota = status in (429, 401, 403)
    kind = "quota" if quota else ("network" if status >= 500 else "http")
    retryable = status in (408, 500, 502, 503, 504)
    snippet = " ".join(body.split())[:240]
    if provider == "gemini" and status == 404 and "model" in snippet.lower():
        suggestion = ""
        marker = "use models/"
        if marker in snippet:
            suggestion = snippet.split(marker, 1)[1].split()[0].rstrip('.,"')
        hint = "this Gemini model is not available for your key"
        if suggestion:
            hint += f" - try '{suggestion}' in Settings > Providers"
        return ProviderError(provider, f"{hint}. HTTP 404: {snippet}", kind=kind,
                             retryable=False, status=status)
    return ProviderError(provider, f"HTTP {status}: {snippet}", kind=kind,
                         retryable=retryable, status=status)


class GeminiLLM:
    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite"):
        self.api_key = (api_key or "").strip()
        self.model = model
        self.available = bool(self.api_key)

    def complete(self, system: str, prompt: str, max_tokens: int = 2048,
                 temperature: float = 0.85, json_mode: bool = True) -> str:
        if not self.available:
            raise ProviderUnavailable(
                self.name,
                "no Gemini API key saved - paste it under Settings > API keys and click Save settings "
                "(the .env GEMINI_API_KEY line works too, then restart)",
            )
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "topP": 0.95,
                # Newer flash models "think" first and can eat the whole token budget.
                "thinkingConfig": {"thinkingLevel": "low"},
            },
        }
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        text, finish = self._ask(payload)
        if text:
            return text
        if finish == "MAX_TOKENS":
            # The model ran out of room thinking - give it more, once.
            payload["generationConfig"]["maxOutputTokens"] = max(max_tokens * 3, 1024)
            text, finish = self._ask(payload)
            if text:
                return text
            if finish == "MAX_TOKENS":
                # Still all thought, no answer: the lite models do not think at all.
                for model in self._other_models():
                    text, _ = self._ask(payload, model)
                    if text:
                        self.model = model  # keep using the model that answers
                        return text
        if finish == "MAX_TOKENS":
            raise ProviderError(
                self.name,
                "no text (finish=MAX_TOKENS) - the model spent its budget thinking; "
                "set a flash-lite model in Settings > Providers",
                kind="empty",
            )
        raise ProviderError(self.name, f"no text (finish={finish})", kind="empty")

    def _ask(self, payload: dict[str, Any], model: str | None = None) -> tuple[str, str]:
        """Return (text, finishReason) for one model, falling back when it is unavailable."""
        data = self._post(payload, model)
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise ProviderError(self.name, f"empty response ({reason})", kind="blocked")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        return text, str(candidates[0].get("finishReason") or "unknown")

    def _other_models(self) -> list[str]:
        return [m for m in GEMINI_FALLBACK_MODELS if m != self.model]

    def _post(self, payload: dict[str, Any], model: str | None = None) -> dict:
        models = [model] if model else [self.model] + self._other_models()
        failure: ProviderError | None = None
        for candidate in models:
            url = f"{GEMINI_BASE}/{candidate}:generateContent"
            try:
                data = http_json(
                    url, payload, headers={"x-goog-api-key": self.api_key}, timeout=180
                )
            except urllib.error.HTTPError as exc:
                error = _classify_http(self.name, exc.code, exc.read().decode(errors="replace"))
                if error.status in (404, 429, 503) and candidate != models[-1]:
                    failure = error
                    continue  # the model itself is unavailable - try the next one
                raise error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise ProviderError(self.name, f"network error: {exc}", kind="network",
                                    retryable=True) from exc
            if not model and candidate != self.model:
                self.model = candidate  # stay on the model that works
            return data
        raise failure


class OllamaLLM:
    name = "ollama"

    def __init__(self, base_url: str, model: str):
        self.base_url = (base_url or "http://127.0.0.1:11434").rstrip("/")
        self.model = model
        self.available = True

    def complete(self, system: str, prompt: str, max_tokens: int = 1600,
                 temperature: float = 0.8, json_mode: bool = True) -> str:
        payload = {
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "stream": False,
            "keep_alive": 0,  # unload immediately after this call
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": 4096,
                "top_p": 0.9,
            },
        }
        if json_mode:
            payload["format"] = "json"
        try:
            data = http_json(f"{self.base_url}/api/generate", payload, timeout=600)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise _classify_http(self.name, exc.code, body) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(
                self.name,
                f"cannot reach Ollama at {self.base_url} (is it running?)",
                kind="network",
                retryable=False,
            ) from exc
        text = (data.get("response") or "").strip()
        if not text:
            raise ProviderError(self.name, "empty response from Ollama", kind="empty")
        return text


class HuggingFaceLLM:
    name = "huggingface"

    def __init__(self, token: str, model: str):
        self.token = (token or "").strip()
        self.model = model
        self.available = bool(self.token)

    def complete(self, system: str, prompt: str, max_tokens: int = 1400,
                 temperature: float = 0.8, json_mode: bool = True) -> str:
        if not self.available:
            raise ProviderUnavailable(self.name, "no HF token")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            data = http_json(
                HF_ROUTER, payload, headers={"Authorization": f"Bearer {self.token}"}, timeout=120
            )
        except urllib.error.HTTPError as exc:
            raise _classify_http(self.name, exc.code, exc.read().decode(errors="replace")) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(self.name, f"network error: {exc}", kind="network",
                                retryable=True) from exc
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(self.name, "empty response", kind="empty")
        text = ((choices[0].get("message") or {}).get("content") or "").strip()
        if not text:
            raise ProviderError(self.name, "no content", kind="empty")
        return text


class LocalTransformersLLM:
    """Last-resort fully offline LLM. Loads, generates, unloads immediately."""

    name = "local"

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.available = True
        self._pipeline = None

    def complete(self, system: str, prompt: str, max_tokens: int = 900,
                 temperature: float = 0.8, json_mode: bool = True) -> str:
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise ProviderUnavailable(
                self.name, "install requirements-local.txt for the local LLM"
            ) from exc
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        try:
            self._pipeline = pipeline(
                "text-generation",
                model=self.model_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                model_kwargs={"low_cpu_mem_usage": True},
            )
            out = self._pipeline(
                messages,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(0.1, temperature),
                return_full_text=False,
            )
            text = out[0]["generated_text"]
            if isinstance(text, list):  # chat template output
                text = text[-1].get("content", "")
            return str(text).strip()
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(self.name, f"local model failed: {exc}", kind="local") from exc
        finally:
            self._pipeline = None
            hardware.release_memory()


def build_chain(settings: Settings, log=None, retries: int = 2) -> ProviderChain:
    priority = settings.get("llm_priority") or ["gemini", "ollama", "huggingface", "local"]
    if isinstance(priority, str):
        priority = [p.strip() for p in priority.split(",") if p.strip()]

    entries: list[tuple[str, Any]] = []
    factories = {
        "gemini": lambda: GeminiLLM(
            settings.secret("gemini_key"),
            settings.get("gemini_model", "gemini-3.5-flash-lite"),
        ),
        "ollama": lambda: OllamaLLM(
            settings.get("ollama_url", "http://127.0.0.1:11434"),
            settings.get("ollama_model", "llama3.2:3b"),
        ),
        "huggingface": lambda: HuggingFaceLLM(
            settings.secret("hf_token"),
            settings.get("hf_model", "Qwen/Qwen2.5-7B-Instruct"),
        ),
        "local": lambda: LocalTransformersLLM(
            settings.get("hf_local_model", "Qwen/Qwen2.5-1.5B-Instruct")
        ),
    }
    for name in priority:
        key = str(name).strip().lower()
        if key in factories:
            entries.append((key, factories[key]))
    if not entries:
        entries.append(("gemini", factories["gemini"]))
    return ProviderChain(entries, log=log, retries=retries)


def test_provider(settings: Settings, target: str, overrides: dict | None = None) -> dict:
    """Connection test for the Settings -> Test buttons.

    `overrides` lets the UI test values that have been typed but not saved yet
    (secrets included - they stay in memory and are never logged).
    """
    target = (target or "").lower()
    overrides = overrides or {}

    def value(key: str, default: Any = "") -> Any:
        typed = overrides.get(key)
        if isinstance(typed, str) and typed.strip():
            return typed.strip()
        if key in SECRET_KEYS:
            return settings.secret(key)
        return settings.get(key, default)

    try:
        if target == "gemini":
            provider = GeminiLLM(value("gemini_key"), value("gemini_model", "gemini-3.5-flash-lite"))
            text = provider.complete(
                "Reply with JSON only.", 'Return {"ok": true}', max_tokens=128
            )
            return {"ok": True, "detail": f"Gemini responded: {text[:60]}"}
        if target == "ollama":
            base = str(value("ollama_url", "http://127.0.0.1:11434")).rstrip("/")
            data = http_json(f"{base}/api/tags", timeout=10)
            names = [m.get("name") for m in data.get("models", [])]
            wanted = str(value("ollama_model", "llama3.2:3b"))
            present = any(wanted.split(":")[0] in (n or "") for n in names)
            detail = f"Ollama reachable. Models: {', '.join(names[:6]) or 'none'}"
            if not present:
                detail += f" - run: ollama pull {wanted}"
            return {"ok": True, "detail": detail}
        if target == "huggingface":
            from .utils import http_json as h
            h(
                "https://huggingface.co/api/whoami-v2",
                headers={"Authorization": f"Bearer {value('hf_token')}"},
                timeout=15,
            )
            return {"ok": True, "detail": "Hugging Face token accepted."}
        if target == "ffmpeg":
            from .utils import detect_ffmpeg

            info = detect_ffmpeg(force=True)
            if not info.ready:
                return {"ok": False, "detail": info.install_hint}
            enc = "h264_nvenc" if info.nvenc_usable else "libx264"
            return {"ok": True, "detail": f"FFmpeg OK ({info.version[:60]}), encoder {enc}"}
        if target == "pexels":
            from .utils import http_json as h
            h(
                url_query("https://api.pexels.com/v1/search", query="sky", per_page=1),
                headers={"Authorization": str(value("pexels_key"))},
                timeout=20,
            )
            return {"ok": True, "detail": "Pexels key works."}
        if target == "pixabay":
            from .utils import http_json as h
            h(
                url_query("https://pixabay.com/api/", key=str(value("pixabay_key")),
                          q="sky", per_page=3),
                timeout=20,
            )
            return {"ok": True, "detail": "Pixabay key works."}
        return {"ok": False, "detail": f"Unknown target: {target}"}
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        return {"ok": False, "detail": f"{type(exc).__name__}: {str(exc)[:220]}"}
