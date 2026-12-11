#!/usr/bin/env bash
# Variables shared by all scripts. Edit here, or override per command:
#   MODEL_PATH=Qwen/Qwen3-8B bash scripts/20_train_sft.sh memory
# Every script sources this file; there is no need to run it directly.

export ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export DATA=${DATA:-$ROOT/data}
export OUT=${OUT:-$ROOT/outputs}
export CKPT=${CKPT:-$ROOT/checkpoints}

# ---- Student model ----
# Qwen3-4B-Instruct-2507 is a non-thinking model and never emits <think>.
# For Qwen/Qwen3-8B (hybrid thinking model), thinking must be disabled: export ENABLE_THINKING=false
export MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}
export ENABLE_THINKING=${ENABLE_THINKING:-unset}        # unset | true | false

# ---- Retrieval ----
export RETRIEVER_URL=${RETRIEVER_URL:-http://127.0.0.1:8000}
export RETRIEVER_PORT=${RETRIEVER_PORT:-8000}
export WIKI_DIR=${WIKI_DIR:-$DATA/wiki}
export E5_PATH=${E5_PATH:-intfloat/e5-base-v2}

# ---- Inference server (OpenAI-compatible vLLM server from script 03; used for filtering and evaluation) ----
export SERVE_PORT=${SERVE_PORT:-8001}
export SERVE_URL=${SERVE_URL:-http://127.0.0.1:$SERVE_PORT/v1}

# ---- Teacher model (any OpenAI-compatible endpoint; a large model served locally with script 03 also works) ----
export TEACHER_URL=${TEACHER_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}
export TEACHER_MODEL=${TEACHER_MODEL:-qwen-max}
# export OPENAI_API_KEY=sk-...   # key for the teacher endpoint; not needed for a local vLLM server

# ---- Hardware ----
export NGPUS=${NGPUS:-1}
export LORA_RANK=${LORA_RANK:-0}          # 0 = full fine-tuning; set to 64 when GPU memory is tight

# ---- Logging ----
# Defaults to tensorboard, which works offline (`tensorboard --logdir tensorboard_log`).
# For Weights & Biases use '["console","wandb"]'.
export LOGGER=${LOGGER:-'["console","tensorboard"]'}

# If huggingface.co is unreachable, set a mirror: export HF_ENDPOINT=https://hf-mirror.com
