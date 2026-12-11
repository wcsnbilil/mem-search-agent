#!/usr/bin/env bash
# 阶段 2：SFT 冷启动。用法：bash scripts/20_train_sft.sh memory|full
# 目的不是把分数刷高，而是让模型稳定输出 <memory> + <tool_call>/<answer> 的格式，并学到基本的多跳搜索套路，
# 这样 RL 一开始就有非零奖励可学。
set -euo pipefail
source "$(dirname "$0")/env.sh"

MODE=${1:?usage: 20_train_sft.sh memory|full}
SAVE=$CKPT/sft_$MODE
# full 模式一条样本是整段多轮对话，序列长得多
if [ "$MODE" = memory ]; then MAX_LEN=${MAX_LEN:-4096}; else MAX_LEN=${MAX_LEN:-12288}; fi

EXTRA=()
if [ "$LORA_RANK" != 0 ]; then EXTRA+=(model.lora_rank="$LORA_RANK" model.lora_alpha=$((LORA_RANK * 2))); fi
if [ "$ENABLE_THINKING" != unset ]; then EXTRA+=(data.enable_thinking_default="$ENABLE_THINKING"); fi

torchrun --nnodes=1 --nproc_per_node="$NGPUS" -m verl.trainer.sft_trainer \
    data.train_files="$DATA/sft/$MODE/train.parquet" \
    data.val_files="$DATA/sft/$MODE/val.parquet" \
    data.messages_key=messages \
    data.tools_key=tools \
    data.max_length="$MAX_LEN" \
    data.truncation=right \
    data.train_batch_size="${SFT_BATCH:-64}" \
    data.micro_batch_size_per_gpu="${SFT_MICRO_BATCH:-2}" \
    data.max_token_len_per_gpu="${SFT_TOKENS_PER_GPU:-16384}" \
    model.path="$MODEL_PATH" \
    model.use_remove_padding=true \
    model.enable_gradient_checkpointing=true \
    engine=fsdp \
    optim.lr="${SFT_LR:-1e-5}" \
    optim.lr_warmup_steps_ratio=0.05 \
    optim.lr_scheduler_type=cosine \
    checkpoint.save_contents='["model","optimizer","extra","hf_model"]' \
    trainer.default_local_dir="$SAVE" \
    trainer.project_name=memsearch \
    trainer.experiment_name="sft_$MODE" \
    trainer.total_epochs="${SFT_EPOCHS:-3}" \
    trainer.save_freq="${SFT_SAVE_FREQ:-200}" \
    trainer.test_freq="${SFT_TEST_FREQ:-100}" \
    trainer.max_ckpt_to_keep=2 \
    trainer.logger="$LOGGER" \
    "${EXTRA[@]}" "${@:2}"

echo "HF checkpoint: $(find "$SAVE" -type d -name huggingface | sort -V | tail -1)"
