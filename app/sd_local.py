"""Local Stable Diffusion, tuned for <=4 GB VRAM (SD-Turbo / SD 1.5 fp16).

Deliberately NOT SDXL. Loads, renders one image, unloads. Includes the known
GTX 16xx black-image workaround (retry in fp32) and gracefully explains how to
install the optional extra when torch/diffusers are missing.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from . import hardware
from .config import Settings
from .providers import ProviderError, ProviderUnavailable

MODELS = {
    "sd-turbo": "stabilityai/sd-turbo",
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5",
}
NEGATIVE = (
    "text, letters, watermark, logo, signature, blurry, low quality, deformed, "
    "extra limbs, bad anatomy, oversaturated"
)


def _deps_available() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("diffusers") is not None
    )


class LocalSDImage:
    name = "local_sd"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_key = str(settings.get("sd_model", "sd-turbo")).lower()
        self.model_id = MODELS.get(self.model_key, MODELS["sd-turbo"])
        self.available = _deps_available()

    # ------------------------------------------------------------------ public
    def generate(self, scene: dict, script: dict, style: str, aspect: str,
                 out_path: Path) -> dict:
        if not self.available:
            raise ProviderUnavailable(
                self.name,
                "torch/diffusers not installed - see requirements-local.txt "
                "(optional extra; the app works without it)",
            )
        width, height = self._dims(aspect)
        prompt = f"{scene.get('image_prompt', '')}, {style}".strip(", ")

        image = self._render(prompt, width, height, dtype_name="auto")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_path)
        if out_path.exists():
            from .utils import image_is_black

            if image_is_black(out_path):
                # GTX 16xx / Pascal fp16 bug -> retry once in fp32
                out_path.unlink(missing_ok=True)
                image = self._render(prompt, width, height, dtype_name="float32")
                image.save(out_path)
                if image_is_black(out_path):
                    raise ProviderError(
                        self.name,
                        "all-black output even in fp32 - try the stock or Gemini image provider",
                        kind="black",
                    )
                return {
                    "provider": self.name,
                    "model": self.model_id,
                    "note": "fp32 fallback (fp16 produced a black image)",
                    "license": "OpenRAIL / CreativeML license",
                }
        return {"provider": self.name, "model": self.model_id, "license": "OpenRAIL / CreativeML license"}

    # ------------------------------------------------------------------ helpers
    def _dims(self, aspect: str) -> tuple[int, int]:
        sd = self.settings.get("sd_model", "sd-turbo")
        if aspect == "9:16":
            return (288, 512)
        if aspect == "1:1":
            return (512, 512)
        return (512, 288) if sd == "sd-turbo" else (512, 320)

    def _steps(self) -> int:
        configured = self.settings.get_int("sd_steps", 0)
        if configured:
            return configured
        return 2 if self.model_key == "sd-turbo" else 18

    def _render(self, prompt: str, width: int, height: int, dtype_name: str = "auto"):
        import torch
        from diffusers import AutoPipelineForText2Image

        cuda = torch.cuda.is_available()
        vram_mb = 0
        if cuda:
            try:
                vram_mb = int(torch.cuda.get_device_properties(0).total_memory / 1024**2)
            except Exception:
                vram_mb = 0
        capability = torch.cuda.get_device_capability(0) if cuda else (0, 0)
        if dtype_name == "auto":
            # fp16 is unreliable on pre-Turing (sm_70) cards and broken on some GTX16xx
            use_fp16 = cuda and capability and capability[0] >= 7
        else:
            use_fp16 = dtype_name == "float16"
        dtype = torch.float16 if use_fp16 else torch.float32

        pipe = None
        try:
            try:
                pipe = AutoPipelineForText2Image.from_pretrained(
                    self.model_id,
                    torch_dtype=dtype,
                    variant="fp16" if use_fp16 else None,
                    safety_checker=None,
                    requires_safety_checker=False,
                )
            except (OSError, ValueError):
                pipe = AutoPipelineForText2Image.from_pretrained(
                    self.model_id,
                    torch_dtype=dtype,
                    safety_checker=None,
                    requires_safety_checker=False,
                )

            pipe.set_progress_bar_config(disable=True)
            try:
                pipe.enable_attention_slicing("max")
            except Exception:
                pass
            try:
                pipe.vae.enable_tiling()
                pipe.vae.enable_slicing()
            except Exception:
                pass
            if cuda:
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                except Exception:
                    pass
                if vram_mb and vram_mb < 4200:
                    try:
                        pipe.enable_model_cpu_offload()
                    except Exception:
                        try:
                            pipe.enable_sequential_cpu_offload()
                        except Exception:
                            pipe.to("cuda")
                else:
                    pipe.to("cuda")
            else:
                pipe.to("cpu")

            kwargs = {
                "prompt": prompt,
                "num_inference_steps": self._steps(),
                "width": width,
                "height": height,
                "guidance_scale": 0.0 if self.model_key == "sd-turbo" else 7.0,
                "num_images_per_prompt": 1,
            }
            if self.model_key != "sd-turbo":
                kwargs["negative_prompt"] = NEGATIVE
            result = pipe(**kwargs)
            return result.images[0]
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced as a provider failure
            hint = ""
            if "out of memory" in str(exc).lower():
                hint = " (VRAM exhausted: lower resolution, use cpu-only, or SD-Turbo)"
            raise ProviderError(
                self.name, f"diffusion failed: {type(exc).__name__}: {str(exc)[:200]}{hint}",
                kind="local",
            ) from exc
        finally:
            pipe = None
            hardware.release_memory()
