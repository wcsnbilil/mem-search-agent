#!/usr/bin/env bash
# First thing to run on a GPU machine: a 10-20 minute check that verl + vLLM + this project's agent loops work
# end to end with a real model.
# Needs no Wikipedia corpus or retrieval service (built-in toy corpus), no SFT (base model), and runs 2 training steps.
#   bash scripts/smoke_gpu.sh memory     # then again with: full
# What to check:
#   1. Both steps and validation finish without errors, and metrics appear in the log.
#   2. format_error_rate in the log. The base model has not learned the format, so a high value is expected;
#      exactly 1.0 points to a prompt or parsing bug.
#   3. The tokenization sanity check passes (full mode verifies chat-template token merging at startup).
set -euo pipefail
source "$(dirname "$0")/env.sh"

MODE=${1:?usage: smoke_gpu.sh memory|full}
W=${SMOKE_DIR:-/tmp/memsearch_smoke_gpu}
mkdir -p "$W"
python -m memsearch.data.download toy --out "$W/raw"
python -m memsearch.data.compose --pools "$W/raw/toy/train.jsonl" --k-dist 1:0.5,2:0.5 --n 32 --max-reuse 4 \
    --prefix smoke --out "$W/tasks/train.jsonl"
python -m memsearch.data.compose --pools "$W/raw/toy/dev.jsonl" --k-dist 1:0.5,2:0.5 --n 8 --max-reuse 4 \
    --prefix smoke-val --out "$W/tasks/val.jsonl"
python -m memsearch.data.build_rl --tasks "$W/tasks/train.jsonl" --split train --out-dir "$W/rl_$MODE"
python -m memsearch.data.build_rl --tasks "$W/tasks/val.jsonl" --split val --out-dir "$W/rl_$MODE"

DATA=$W CKPT=$W/ckpt OUT=$W/out INIT=$MODEL_PATH TOOL_CONFIG=$ROOT/configs/search_tool_toy.yaml \
TRAIN_BATCH=8 MINI_BATCH=8 ROLLOUT_N=4 LOGGER='["console"]' \
    bash "$ROOT/scripts/31_train_grpo.sh" "$MODE" \
    trainer.total_training_steps=2 trainer.test_freq=1 trainer.save_freq=-1 trainer.val_before_train=True "${@:2}"
