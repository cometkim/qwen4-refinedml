#!/usr/bin/env bash
# Reference engine-neutral vLLM launcher for Qwen4-35B-A3B + RefinedML LoRA adapter.
# Once up, set:
#   export STUDENT_API_BASE=http://127.0.0.1:8095/v1
#   export STUDENT_MODEL=refinedml
set -euo pipefail
BASE_MODEL="${BASE_MODEL_DIR:-Qwen/Qwen4-35B-A3B}"
LORA_DIR="${LORA_ADAPTER_DIR:-runs/refinedml/final}"
PORT="${STUDENT_PORT:-8095}"

vllm serve "$BASE_MODEL" \
  --port "$PORT" \
  --enable-lora \
  --lora-modules "refinedml=${LORA_DIR}" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
