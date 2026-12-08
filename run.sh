#!/usr/bin/env bash
# One-command launcher for macOS (also works on Linux).
#   ./run.sh            -> sets up .venv on first run, starts the server, opens the browser
#   DEVICE=cpu ./run.sh -> force CPU if Apple GPU (MPS) misbehaves
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8000}"

if [ ! -d .venv ]; then
  echo "▸ creating virtualenv (first run only)…"
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip >/dev/null
  .venv/bin/pip install -r requirements.txt
fi

if ! command -v tesseract >/dev/null 2>&1; then
  echo "▸ Tesseract not found – the 'off-the-shelf OCR' card will use cached results for samples."
  echo "  For live comparison on uploads:  brew install tesseract tesseract-lang"
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONWARNINGS=ignore
( sleep 4 && open "http://localhost:${PORT}" 2>/dev/null || xdg-open "http://localhost:${PORT}" 2>/dev/null || true ) &
exec .venv/bin/uvicorn app:app --app-dir backend --host 127.0.0.1 --port "$PORT"
