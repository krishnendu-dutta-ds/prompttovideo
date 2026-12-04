"""EXPERIMENTAL browser-session provider configuration.

Selectors live here only, so a site change is a one-file fix. This provider is
off by default, requires a manual login, never stores passwords, and may violate
the target service's terms. Treat it as fragile: it is a last resort.
"""

from __future__ import annotations

BROWSER_ENABLED_DEFAULT = False

# Fill these in for the site you are logged into. The provider stays disabled
# until `enable_browser_provider` is on in Settings AND a selectors set is valid.
SITE = {
    "name": "generic-image-site",
    "home_url": "",  # e.g. https://example.com/create
    "prompt_selector": "textarea",            # where the prompt is typed
    "submit_selector": "button[type=submit]",  # generate button
    "result_selector": "img[data-result]",     # generated image appears here
    "download_selector": "",                   # optional direct download button
    "ready_timeout_sec": 120,
}

# Extra safety rails
MAX_IMAGES_PER_RUN = 40
HEADLESS = False  # visible window so the human can log in / solve a challenge
