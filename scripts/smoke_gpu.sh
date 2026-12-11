#!/usr/bin/env bash
# 租到卡后的第一件事：花 10~20 分钟、几块钱，确认 verl + vLLM + 本项目的 agent loop 在真模型上能跑通。
# 不需要维基语料和检索服务（用内置玩具语料），不需要 SFT（直接用基座模型），只跑 2 个训练步。
#   bash scripts/smoke_gpu.sh memory     # 再跑一次 full
# 看什么：
#   1. 没有报错地跑完 2 步，日志里出现 val-aux / critic/score 之类的指标
#   2. 日志里的 format_error_rate：基座模型没学过格式，偏高是正常的；但如果是 1.0，说明提示词或解析有问题
#   3. tokenization sanity check 没有报错（full 模式会检查 chat template 的拼接一致性）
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
    trainer.total_training_steps=2 trainer.test_freq=1 trainer.save_freq=-1 trainer.val_before_train=True
