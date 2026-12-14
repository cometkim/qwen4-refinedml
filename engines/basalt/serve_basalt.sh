#!/usr/bin/env bash
# Standalone launcher for Basalt Gemma-4 teacher endpoint.
set -euo pipefail
CONFIG="${BASALT_CONFIG:-basalt/gemma4-31b.json}"
PORT="${BASALT_PORT:-8085}"
uv run python engines/basalt/serve_basalt.py start --config "$CONFIG" --port "$PORT"
