"""Image providers. Chain order: Gemini -> stock -> local SD -> HTTP API -> placeholder.

Every provider returns metadata (provider + attribution/license) so the output
folder can carry licensing information when stock photos are used.
"""

from __future__ import annotations

import base64
import hashlib
import random
import urllib.error
from pathlib import Path
from typing import Any

from .config import Settings
from .providers import ProviderChain, ProviderError, ProviderUnavailable
from .utils import download, http_json, image_is_black, url_query

ASPECTS = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (1024, 1024)}

GEMINI_IMAGE_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

NEGATIVE = "text, letters, words, watermark, logo, signature, blurry, deformed, extra limbs, low quality"


def aspect_size(aspect: str) -> tuple[int, int]:
    return ASPECTS.get(aspect, ASPECTS["16:9"])


def _target_ratio(aspect: str) -> float:
    w, h = aspect_size(aspect)
    return w / h


def crop_to_aspect(path: Path, aspect: str) -> None:
    """Center-crop in place so every provider yields the same aspect ratio."""
    from PIL import Image

    ratio = _target_ratio(aspect)
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if abs(w / h - ratio) < 0.01:
            return
        if w / h > ratio:
            new_w = int(round(h * ratio))
            left = (w - new_w) // 2
            box = (left, 0, left + new_w, h)
        else:
            new_h = int(round(w / ratio))
            top = (h - new_h) // 2
            box = (0, top, w, top + new_h)
        img.crop(box).save(path, quality=92)


def upscale_with_realesrgan(path: Path, bin_path: str, log=lambda msg: None) -> bool:
    """Optional high-quality upscale before FFmpeg's Lanczos fallback."""
    import subprocess

    exe = Path(str(bin_path)).expanduser()
    if not exe.exists():
        log(f"Real-ESRGAN binary not found at {exe} - using FFmpeg upscale.")
        return False
    tmp = path.with_name(path.stem + "_esrgan.png")
    try:
        proc = subprocess.run(
            [str(exe), "-i", str(path), "-o", str(tmp), "-n", "realesrgan-x4plus", "-s", "2"],
            capture_output=True,
            timeout=900,
            text=True,
        )
        if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(path)
            return True
        log(f"Real-ESRGAN failed (exit {proc.returncode}) - using FFmpeg upscale.")
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"Real-ESRGAN failed ({type(exc).__name__}) - using FFmpeg upscale.")
    finally:
        tmp.unlink(missing_ok=True)
    return False


def _scene_query(scene: dict, script: dict, style: str) -> str:
    words = [str(k) for k in (scene.get("keywords") or [])][:4]
    if not words:
        words = [w for w in str(scene.get("image_prompt", "")).split() if len(w) > 4][:5]
    subject = " ".join(words) if words else str(script.get("title", "cinematic scene"))
    return f"{subject.strip()}, {style}" if style else subject.strip()


GEMINI_IMAGE_FALLBACKS = ("gemini-3.1-flash-image", "gemini-2.5-flash-image")


class GeminiImage:
    name = "gemini_image"

    def __init__(self, settings: Settings):
        self.api_key = settings.secret("gemini_key")
        self.model = settings.get("gemini_image_model", "gemini-3.1-flash-image")
        self.available = bool(self.api_key)

    def generate(self, scene: dict, script: dict, style: str, aspect: str,
                 out_path: Path) -> dict:
        if not self.available:
            raise ProviderUnavailable(self.name, "no Gemini API key")
        prompt = (
            f"{scene.get('image_prompt', '')}. Style: {style}. "
            f"Wide cinematic composition for a {aspect} video frame, high detail, "
            f"natural lighting, no text, no watermark."
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"]},
        }
        models = [self.model] + [m for m in GEMINI_IMAGE_FALLBACKS if m != self.model]
        data = None
        error: ProviderError | None = None
        for model in models:
            try:
                data = http_json(
                    f"{GEMINI_IMAGE_BASE}/{model}:generateContent",
                    payload,
                    headers={"x-goog-api-key": self.api_key},
                    timeout=180,
                )
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")[:200]
                error = ProviderError(
                    self.name, f"HTTP {exc.code}: {body}", kind="http",
                    retryable=exc.code in (500, 502, 503),
                    status=exc.code,
                )
                if exc.code in (404, 429, 503) and model != models[-1]:
                    continue  # try the next image model before giving up
                raise error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise ProviderError(self.name, f"network: {exc}", kind="network",
                                    retryable=True) from exc
            if model != self.model:
                self.model = model
            break
        if data is None:
            raise error or ProviderError(self.name, "no image model answered", kind="http")

        candidates = data.get("candidates") or []
        for cand in candidates:
            for part in (cand.get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(base64.b64decode(inline["data"]))
                    crop_to_aspect(out_path, aspect)
                    return {"provider": self.name, "model": self.model, "license": "AI generated (Gemini)"}
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no image in response")
        raise ProviderError(self.name, f"no image returned ({reason})", kind="empty")


class StockImage:
    name = "stock"

    def __init__(self, settings: Settings):
        self.pexels = settings.secret("pexels_key")
        self.pixabay = settings.secret("pixabay_key")
        self.preference = str(settings.get("stock_provider", "auto")).lower()
        self.available = bool(self.pexels or self.pixabay)

    def generate(self, scene: dict, script: dict, style: str, aspect: str,
                 out_path: Path) -> dict:
        if not self.available:
            raise ProviderUnavailable(self.name, "no Pexels/Pixabay key")
        query = _scene_query(scene, script, "")  # stock search ignores style words
        orientation = "portrait" if aspect == "9:16" else "landscape"
        errors: list[str] = []

        order = [self.preference] if self.preference in ("pexels", "pixabay") else []
        order += [p for p in ("pexels", "pixabay") if p not in order]
        for source in order:
            try:
                if source == "pexels" and self.pexels:
                    meta = self._pexels(query, orientation, out_path)
                elif source == "pixabay" and self.pixabay:
                    meta = self._pixabay(query, orientation, out_path)
                else:
                    continue
                crop_to_aspect(out_path, aspect)
                return meta
            except (ProviderError, urllib.error.URLError, OSError, ValueError) as exc:
                errors.append(f"{source}: {exc}")
        raise ProviderError(self.name, "; ".join(errors)[:240], kind="stock")

    def _pexels(self, query: str, orientation: str, out_path: Path) -> dict:
        data = http_json(
            url_query(
                "https://api.pexels.com/v1/search",
                query=query[:90],
                per_page=8,
                orientation=orientation,
                size="large",
            ),
            headers={"Authorization": self.pexels},
            timeout=45,
        )
        photos = data.get("photos") or []
        if not photos:
            raise ProviderError(self.name, f"no Pexels result for '{query[:40]}'", kind="empty")
        photo = random.choice(photos[:5])
        src = (photo.get("src") or {})
        url = src.get("large2x") or src.get("large") or src.get("original")
        if not url:
            raise ProviderError(self.name, "Pexels photo had no URL", kind="empty")
        download(url, out_path, timeout=90)
        return {
            "provider": self.name,
            "source": "Pexels",
            "photographer": photo.get("photographer", ""),
            "page": photo.get("url", ""),
            "license": "Pexels License (free to use, attribution appreciated)",
            "query": query,
        }

    def _pixabay(self, query: str, orientation: str, out_path: Path) -> dict:
        data = http_json(
            url_query(
                "https://pixabay.com/api/",
                key=self.pixabay,
                q=query[:100],
                image_type="photo",
                orientation="vertical" if orientation == "portrait" else "horizontal",
                per_page=8,
                safesearch="true",
            ),
            timeout=45,
        )
        hits = data.get("hits") or []
        if not hits:
            raise ProviderError(self.name, f"no Pixabay result for '{query[:40]}'", kind="empty")
        hit = random.choice(hits[:5])
        url = hit.get("largeImageURL") or hit.get("webformatURL")
        if not url:
            raise ProviderError(self.name, "Pixabay hit had no URL", kind="empty")
        download(url, out_path, timeout=90)
        return {
            "provider": self.name,
            "source": "Pixabay",
            "photographer": hit.get("user", ""),
            "page": hit.get("pageURL", ""),
            "license": "Pixabay Content License",
            "query": query,
        }


MODE_GRADIENTS = [
    ((28, 32, 58), (12, 14, 28)),
    ((52, 22, 60), (14, 12, 32)),
    ((18, 46, 54), (10, 20, 26)),
    ((64, 34, 18), (22, 14, 10)),
    ((22, 42, 32), (10, 18, 15)),
    ((46, 20, 30), (16, 10, 14)),
]


class PlaceholderImage:
    """Always-available gradient card so the pipeline can never dead-end."""

    name = "placeholder"
    available = True

    def generate(self, scene: dict, script: dict, style: str, aspect: str,
                 out_path: Path) -> dict:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont

        width, height = aspect_size(aspect)
        seed = hashlib.sha256(
            f"{script.get('title', '')}{scene.get('id', '')}".encode()
        ).hexdigest()
        idx = int(seed[:2], 16) % len(MODE_GRADIENTS)
        top, bottom = MODE_GRADIENTS[idx]

        img = Image.new("RGB", (width, height), top)
        draw = ImageDraw.Draw(img)
        for y in range(height):
            t = y / max(1, height - 1)
            draw.line(
                [(0, y), (width, y)],
                fill=(
                    int(top[0] + (bottom[0] - top[0]) * t),
                    int(top[1] + (bottom[1] - top[1]) * t),
                    int(top[2] + (bottom[2] - top[2]) * t),
                ),
            )
        glow = Image.new("RGB", (width, height), (0, 0, 0))
        gdraw = ImageDraw.Draw(glow)
        rnd = random.Random(seed)
        for _ in range(3):
            r = rnd.randint(width // 6, width // 3)
            cx, cy = rnd.randint(0, width), rnd.randint(0, height)
            gdraw.ellipse([cx - r, cy - r, cx + r, cy + r],
                          fill=(rnd.randint(40, 110), rnd.randint(30, 80), rnd.randint(60, 130)))
        glow = glow.filter(ImageFilter.GaussianBlur(radius=max(24, width // 24)))
        img = Image.blend(img, Image.blend(img, glow, 0.55), 0.5)
        draw = ImageDraw.Draw(img)

        def font(size: int):
            for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
                try:
                    return ImageFont.truetype(name, size)
                except OSError:
                    continue
            return ImageFont.load_default()

        def wrap(text: str, fnt, max_width: int, limit: int = 4) -> list[str]:
            words, lines, line = text.split(), [], ""
            for word in words:
                cand = f"{line} {word}".strip()
                if draw.textlength(cand, font=fnt) > max_width and line:
                    lines.append(line)
                    line = word
                else:
                    line = cand
            if line:
                lines.append(line)
            return lines[:limit]

        title_font = font(max(30, width // 14))
        small_font = font(max(16, width // 42))
        title = str(script.get("title") or "PromptToVideo")
        title_lines = wrap(title, title_font, int(width * 0.82), limit=3)
        y = int(height * 0.34) - len(title_lines) * int(title_font.size * 0.6)
        for line in title_lines:
            tw = draw.textlength(line, font=title_font)
            draw.text(((width - tw) / 2, y), line, font=title_font, fill=(242, 238, 255))
            y += int(title_font.size * 1.2)

        caption = f"Scene {scene.get('id', '')}"
        cw = draw.textlength(caption, font=small_font)
        draw.text(((width - cw) / 2, y + int(height * 0.03)), caption,
                  font=small_font, fill=(190, 182, 220))

        # No narration text here on purpose: subtitles are burned in at render
        # time, so drawing the line again would duplicate it on screen.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, quality=92)
        return {"provider": self.name, "license": "Generated placeholder (no attribution needed)"}


def build_chain(settings: Settings, log=None) -> ProviderChain:
    priority = settings.get("image_priority") or ["gemini_image", "stock", "local_sd", "http_api", "placeholder"]
    if isinstance(priority, str):
        priority = [p.strip() for p in priority.split(",") if p.strip()]

    def _sd():
        from .sd_local import LocalSDImage

        return LocalSDImage(settings)

    def _http():
        from .http_image import HttpImageApi

        return HttpImageApi(settings)

    def _browser():
        from .browser_provider import BrowserSessionImage

        return BrowserSessionImage(settings, log=log)

    factories: dict[str, Any] = {
        "gemini_image": lambda: GeminiImage(settings),
        "stock": lambda: StockImage(settings),
        "local_sd": _sd,
        "http_api": _http,
        "browser_session": _browser,
        "placeholder": lambda: PlaceholderImage(),
    }
    allow_browser = settings.get_bool("enable_browser_provider", False)
    entries: list[tuple[str, Any]] = []
    for name in priority:
        key = str(name).strip().lower()
        if key == "browser_session" and not allow_browser:
            continue
        if key in factories:
            entries.append((key, factories[key]))
    if not any(name == "placeholder" for name, _ in entries):
        entries.append(("placeholder", factories["placeholder"]))
    return ProviderChain(entries, log=log, retries=1)


def generate_scene_image(
    *,
    scene: dict,
    script: dict,
    style: str,
    aspect: str,
    out_path: Path,
    settings: Settings,
    log=lambda msg: None,
    on_switch=None,
) -> dict:
    """Generate one image, crop to aspect, reject near-black output."""
    chain = build_chain(settings, log=log)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    attempts = 0
    while True:
        meta: dict = chain.call(
            "generate", scene, script, style, aspect, out_path, on_switch=on_switch
        )
        attempts += 1
        if not out_path.exists():
            raise ProviderError(meta.get("provider", "image"), "provider wrote no file")
        provider = meta.get("provider", "")
        if provider != "placeholder" and image_is_black(out_path):
            log(f"Scene {scene.get('id')}: black image from {provider} (known GTX16xx/fp16 bug) - retrying.")
            try:
                out_path.unlink()
            except OSError:
                pass
            if attempts >= 3:
                raise ProviderError(provider, "repeated all-black images", kind="black")
            continue
        meta["file"] = out_path.name
        return meta
