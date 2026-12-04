#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "[ERROR] python3 not found. Install Python 3.11+."; exit 1; }

if [ ! -x ".venv/bin/python" ]; then
  echo "[setup] Creating virtual environment..."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  echo "[setup] Installing base requirements (small, CPU friendly)..."
  .venv/bin/python -m pip install -r requirements.txt
fi

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "[setup] Created .env - add your free Gemini key there when you have one."
fi

mkdir -p music data projects

if [ ! -x "bin/ffmpeg" ] && ! command -v ffmpeg >/dev/null 2>&1; then
  echo
  echo "[WARN] FFmpeg is not installed. Rendering needs it:"
  echo "       Debian/Ubuntu: sudo apt install ffmpeg"
  echo "       Fedora:        sudo dnf install ffmpeg"
  echo "       Arch:          sudo pacman -S ffmpeg"
  echo "       (or place ffmpeg + ffprobe binaries in ./bin)"
  echo
fi

exec .venv/bin/python run.py
