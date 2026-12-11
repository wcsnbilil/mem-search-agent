#!/usr/bin/env bash
# 所有脚本共用的变量。改这里，或者在命令前临时覆盖：MODEL_PATH=Qwen/Qwen3-8B bash scripts/20_train_sft.sh memory
# 用法：每个脚本开头都会 source 这个文件，不需要手动执行。

export ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export DATA=${DATA:-$ROOT/data}
export OUT=${OUT:-$ROOT/outputs}
export CKPT=${CKPT:-$ROOT/checkpoints}

# ---- 学生模型 ----
# Qwen3-4B-Instruct-2507 是纯 non-thinking 版本，不会输出 <think>，最省事。
# 换成 Qwen/Qwen3-8B（混合思考模型）时必须关掉思考：export ENABLE_THINKING=false
export MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}
export ENABLE_THINKING=${ENABLE_THINKING:-unset}        # unset | true | false

# ---- 检索 ----
export RETRIEVER_URL=${RETRIEVER_URL:-http://127.0.0.1:8000}
export RETRIEVER_PORT=${RETRIEVER_PORT:-8000}
export WIKI_DIR=${WIKI_DIR:-$DATA/wiki}
export E5_PATH=${E5_PATH:-intfloat/e5-base-v2}

# ---- 推理服务（脚本 03 用 vLLM 起的 OpenAI 兼容服务，做过滤 / 评测）----
export SERVE_PORT=${SERVE_PORT:-8001}
export SERVE_URL=${SERVE_URL:-http://127.0.0.1:$SERVE_PORT/v1}

# ---- 教师模型（任意 OpenAI 兼容接口；也可以用脚本 03 在本机起一个大模型）----
export TEACHER_URL=${TEACHER_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}
export TEACHER_MODEL=${TEACHER_MODEL:-qwen-max}
# export OPENAI_API_KEY=sk-...   # 教师接口的 key；本机 vLLM 不需要

# ---- 硬件 ----
export NGPUS=${NGPUS:-1}
export LORA_RANK=${LORA_RANK:-0}          # 0 = 全参微调；显存不够时设 64

# ---- 日志 ----
# 默认写 tensorboard（离线可用，`tensorboard --logdir tensorboard_log` 查看）。能连 wandb 就改成 '["console","wandb"]'
export LOGGER=${LOGGER:-'["console","tensorboard"]'}

# 国内机器访问 HuggingFace：export HF_ENDPOINT=https://hf-mirror.com
