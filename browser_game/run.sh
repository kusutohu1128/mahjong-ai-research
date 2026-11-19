#!/usr/bin/env bash
# Start the local mahjong table (CPU only, 127.0.0.1 only).
# Extra args are passed through and override the default, e.g. ./browser_game/run.sh --port 8770
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
export CUDA_VISIBLE_DEVICES=""
exec "$ROOT/.venv/bin/python" "$HERE/server.py" --port "${PORT:-8765}" "$@"
