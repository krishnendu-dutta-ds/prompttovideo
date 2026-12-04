"""Optional adapter for a ComfyUI / Automatic1111 instance the user already runs.

We never install or start these - if they are not there, the chain moves on.
"""

from __future__ import annotations

import base64
import time
import urllib.parse
from pathlib import Path

from .config import Settings
from .providers import ProviderError, ProviderUnavailable
from .utils import http_json


class HttpImageApi:
    name = "http_api"

    def __init__(self, settings: Settings):
        self.url = str(settings.get("http_image_url", "http://127.0.0.1:7860")).rstrip("/")
        self.mode = str(settings.get("http_image_api", "a1111")).lower()
        self.steps = settings.get_int("sd_steps", 0) or (2 if settings.get("sd_model") == "sd-turbo" else 20)
        self.available = bool(self.url)

    def generate(self, scene: dict, script: dict, style: str, aspect: str,
                 out_path: Path) -> dict:
        if not self.available:
            raise ProviderUnavailable(self.name, "no HTTP image API URL configured")
        width, height = {
            "16:9": (768, 432),
            "9:16": (432, 768),
            "1:1": (640, 640),
        }.get(aspect, (768, 432))
        prompt = f"{scene.get('image_prompt', '')}, {style}"
        if self.mode == "comfyui":
            return self._comfy(prompt, width, height, out_path)
        return self._a1111(prompt, width, height, out_path)

    # ------------------------------------------------------------------ A1111
    def _a1111(self, prompt: str, width: int, height: int, out_path: Path) -> dict:
        try:
            data = http_json(
                f"{self.url}/sdapi/v1/txt2img",
                {
                    "prompt": prompt,
                    "negative_prompt": "text, watermark, watermark, blurry, low quality",
                    "steps": self.steps,
                    "width": width,
                    "height": height,
                    "cfg_scale": 5,
                    "sampler_name": "DPM++ 2M",
                },
                timeout=600,
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                self.name,
                f"Automatic1111 at {self.url} unreachable ({type(exc).__name__})",
                kind="http",
            ) from exc
        images = data.get("images") or []
        if not images:
            raise ProviderError(self.name, "A1111 returned no image", kind="empty")
        payload = images[0].split(",", 1)[-1] if images[0].startswith("data:") else images[0]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(payload))
        return {"provider": self.name, "source": "Automatic1111", "license": "local generation"}

    # ------------------------------------------------------------------ ComfyUI
    def _workflow(self, prompt: str, width: int, height: int) -> dict:
        return {
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": int(time.time()) % 1_000_000,
                    "steps": self.steps,
                    "cfg": 5,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "4": {"class_type": "CheckpointLoaderSimple",
                  "inputs": {"ckpt_name": "v1-5-pruned-emaonly.safetensors"}},
            "5": {"class_type": "EmptyLatentImage",
                  "inputs": {"width": width, "height": height, "batch_size": 1}},
            "6": {"class_type": "CLIPTextEncode",
                  "inputs": {"text": prompt, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode",
                  "inputs": {"text": "text, watermark, blurry, low quality", "clip": ["4", 1]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage",
                  "inputs": {"filename_prefix": "p2v", "images": ["8", 0]}},
        }

    def _comfy(self, prompt: str, width: int, height: int, out_path: Path) -> dict:
        try:
            queued = http_json(
                f"{self.url}/prompt", {"prompt": self._workflow(prompt, width, height)}, timeout=60
            )
            prompt_id = queued.get("prompt_id")
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                self.name, f"ComfyUI at {self.url} unreachable ({type(exc).__name__})", kind="http"
            ) from exc
        if not prompt_id:
            raise ProviderError(self.name, "ComfyUI did not queue the prompt", kind="empty")

        deadline = time.time() + 600
        while time.time() < deadline:
            time.sleep(1.5)
            try:
                history = http_json(f"{self.url}/history/{prompt_id}", timeout=30)
            except Exception:
                continue
            entry = history.get(prompt_id) or {}
            outputs = entry.get("outputs") or {}
            for node in outputs.values():
                for image in node.get("images") or []:
                    params = urllib.parse.urlencode(
                        {
                            "filename": image.get("filename", ""),
                            "subfolder": image.get("subfolder", ""),
                            "type": image.get("type", "output"),
                        }
                    )
                    try:
                        from .utils import download

                        download(f"{self.url}/view?{params}", out_path, timeout=90)
                        return {"provider": self.name, "source": "ComfyUI",
                                "license": "local generation"}
                    except Exception as exc:  # noqa: BLE001
                        raise ProviderError(self.name, f"could not fetch ComfyUI image: {exc}") from exc
        raise ProviderError(self.name, "ComfyUI timed out", kind="timeout")

