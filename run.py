"""PromptToVideo launcher: starts the local FastAPI server."""

from __future__ import annotations

import os
import threading
import webbrowser

import uvicorn


def main() -> None:
    from app.utils import load_env

    load_env()

    # Namespaced on purpose: many shells/IDE runtimes preset PORT/HOST, and we
    # must not silently bind to some unrelated port.
    host = os.environ.get("P2V_HOST") or "127.0.0.1"
    try:
        port = int(os.environ.get("P2V_PORT") or 8000)
    except ValueError:
        port = 8000
    url = f"http://{host}:{port}"

    print("=" * 62)
    print("  PromptToVideo")
    print(f"  Open: {url}")
    print("  (Ctrl+C to stop)")
    print("=" * 62)

    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    uvicorn.run("app.main:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
