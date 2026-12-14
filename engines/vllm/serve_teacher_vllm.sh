#!/usr/bin/env bash
# Reference engine-neutral vLLM launcher for Gemma-4-31B-IT teacher endpoint.
# Once up, set:
#   export TEACHER_API_BASE=http://127.0.0.1:8085/v1
#   export TEACHER_MODEL=google/gemma-4-31b-it
set -euo pipefail
TEACHER_MODEL="${TEACHER_MODEL_DIR:-google/gemma-4-31b-it}"
PORT="${TEACHER_PORT:-8085}"

vllm serve "$TEACHER_MODEL" \
  --port "$PORT" \
  --max-model-len 32768
