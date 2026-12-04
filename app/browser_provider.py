"""EXPERIMENTAL logged-in browser-session image provider (off by default).

Uses a persistent Playwright profile so the user logs in manually once. Passwords
are never stored. Fragile by design - selectors live in browser_selectors.py.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

from . import browser_selectors as sel
from .config import DATA_DIR, Settings
from .providers import ProviderError, ProviderUnavailable


class BrowserSessionImage:
    name = "browser_session"

    def __init__(self, settings: Settings, log=None):
        self.settings = settings
        self.log = log or (lambda msg: None)
        self.enabled = settings.get_bool("enable_browser_provider", False)
        self.profile_dir = (
            settings.get("browser_profile_dir") or str(DATA_DIR / "browser_profile")
        )
        self.available = (
            self.enabled
            and bool(sel.SITE.get("home_url"))
            and importlib.util.find_spec("playwright") is not None
        )

    def generate(self, scene: dict, script: dict, style: str, aspect: str,
                 out_path: Path) -> dict:
        if not self.enabled:
            raise ProviderUnavailable(self.name, "experimental provider is disabled")
        if importlib.util.find_spec("playwright") is None:
            raise ProviderUnavailable(self.name, "pip install playwright && playwright install chromium")
        if not sel.SITE.get("home_url"):
            raise ProviderUnavailable(self.name, "no site configured in browser_selectors.py")

        self.log(
            "EXPERIMENTAL browser provider: automated use may break site terms. "
            "Selectors are best-effort."
        )
        from playwright.sync_api import sync_playwright

        prompt = f"{scene.get('image_prompt', '')}, {style}".strip(", ")
        Path(self.profile_dir).mkdir(parents=True, exist_ok=True)
        try:
            with sync_playwright() as pw:
                context = pw.chromium.launch_persistent_context(
                    user_data_dir=self.profile_dir,
                    headless=sel.HEADLESS,
                    viewport={"width": 1280, "height": 900},
                )
                try:
                    page = context.pages[0] if context.pages else context.new_page()
                    page.goto(sel.SITE["home_url"], timeout=60000)
                    self.log(
                        "If you are not logged in, log in now in the browser window "
                        f"({sel.SITE['ready_timeout_sec']}s timeout)."
                    )
                    page.wait_for_selector(sel.SITE["prompt_selector"], timeout=60000)
                    page.fill(sel.SITE["prompt_selector"], prompt)
                    with page.expect_navigation(timeout=10000):
                        page.click(sel.SITE["submit_selector"])
                except Exception:
                    # generation often happens without navigation - keep going
                    try:
                        page.click(sel.SITE["submit_selector"])
                    except Exception as exc:  # noqa: BLE001
                        raise ProviderError(self.name, f"could not submit prompt: {exc}") from exc

                deadline = time.time() + sel.SITE["ready_timeout_sec"]
                image_url = ""
                while time.time() < deadline:
                    page.wait_for_timeout(1500)
                    try:
                        node = page.query_selector(sel.SITE["result_selector"])
                    except Exception:
                        node = None
                    if node:
                        image_url = node.get_attribute("src") or ""
                        if image_url:
                            break
                if not image_url:
                    raise ProviderError(
                        self.name,
                        "no result image found (selectors in browser_selectors.py may be stale)",
                        kind="empty",
                    )
                resp = page.request.get(image_url)
                data = resp.body()
                if not data:
                    raise ProviderError(self.name, "empty image download", kind="empty")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(data)
                return {
                    "provider": self.name,
                    "source": sel.SITE.get("name", "browser session"),
                    "license": "UNKNOWN - generated under your logged-in account",
                    "note": "experimental browser-session capture",
                }
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                self.name, f"browser session failed: {type(exc).__name__}: {str(exc)[:200]}",
                kind="browser",
            ) from exc
