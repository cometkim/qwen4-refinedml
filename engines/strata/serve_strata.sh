#!/usr/bin/env bash
# Standalone Linux/Spark launcher for Strata OpenAI-compatible student endpoint.
set -euo pipefail
CONFIG="${STRATA_CONFIG:-runs/engines/strata.json}"
PARALLEL="${STRATA_PARALLEL:-6}"
ACCESS="${STRATA_ACCESS:-lan}"
PORT="${STRATA_PORT:-8095}"
uv run python engines/strata/serve_strata.py start --config "$CONFIG" --parallel "$PARALLEL" --access "$ACCESS" --port "$PORT"
