#!/usr/bin/env bash
# 用 vLLM 把一个模型起成 OpenAI 兼容服务，供通过率过滤 / 评测使用（训练时不需要，verl 自己管推理引擎）。
#   bash scripts/03_serve_model.sh                         # 基座模型
#   bash scripts/03_serve_model.sh /path/to/huggingface    # SFT / GRPO 导出的 checkpoint
# 服务名固定为 "student"，后续脚本都用这个名字。
set -euo pipefail
source "$(dirname "$0")/env.sh"

SERVE_MODEL=${1:-$MODEL_PATH}
vllm serve "$SERVE_MODEL" --served-model-name "${SERVED_NAME:-student}" --port "$SERVE_PORT" \
    --max-model-len "${MAX_MODEL_LEN:-32768}" --gpu-memory-utilization "${GPU_UTIL:-0.85}" --dtype bfloat16
