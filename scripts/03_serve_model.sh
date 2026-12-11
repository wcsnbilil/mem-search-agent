#!/usr/bin/env bash
# Serve a model with vLLM behind an OpenAI-compatible API, for pass-rate filtering and evaluation.
# Not needed during training: verl manages its own inference engine.
#   bash scripts/03_serve_model.sh                         # base model
#   bash scripts/03_serve_model.sh /path/to/huggingface    # checkpoint exported by SFT / GRPO
# The served model name is always "student"; later scripts rely on it.
set -euo pipefail
source "$(dirname "$0")/env.sh"

SERVE_MODEL=${1:-$MODEL_PATH}
vllm serve "$SERVE_MODEL" --served-model-name "${SERVED_NAME:-student}" --port "$SERVE_PORT" \
    --max-model-len "${MAX_MODEL_LEN:-32768}" --gpu-memory-utilization "${GPU_UTIL:-0.85}" --dtype bfloat16
