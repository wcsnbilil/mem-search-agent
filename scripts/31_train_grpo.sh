#!/usr/bin/env bash
# Stage 4: GRPO. Usage: bash scripts/31_train_grpo.sh memory|full [extra hydra overrides]
# Requires the retrieval service. Stop the vLLM server from script 03 first: verl launches its own vLLM
# engine for rollouts and needs the GPU memory.
#
# The two modes produce very different sequence shapes:
#   memory  Each step is its own sample: prompt = task + memory + 3 passages (~2k tokens), response <= 512.
#   full    One sample per trajectory: the prompt is just the task (~1k tokens); the response holds every
#           generated turn plus every tool result (up to ~10k tokens).
set -euo pipefail
source "$(dirname "$0")/env.sh"

MODE=${1:?usage: 31_train_grpo.sh memory|full}
INIT=${INIT:-$(find "$CKPT/sft_$MODE" -type d -name huggingface | sort -V | tail -1)}
[ -n "$INIT" ] || { echo "no SFT checkpoint found, set INIT=/path/to/huggingface"; exit 1; }

if [ "$MODE" = memory ]; then
    AGENT=mem_search_agent; PROMPT_LEN=${PROMPT_LEN:-4096}; RESP_LEN=${RESP_LEN:-512}
else
    AGENT=search_agent;     PROMPT_LEN=${PROMPT_LEN:-1536}; RESP_LEN=${RESP_LEN:-10240}
fi

EXTRA=()
if [ "$LORA_RANK" != 0 ]; then
    EXTRA+=(actor_rollout_ref.model.lora_rank="$LORA_RANK" actor_rollout_ref.model.lora_alpha=$((LORA_RANK * 2)))
    # With LoRA, let vLLM load the base weights itself so that only the adapter is synced each step;
    # the default (dummy weights + full state-dict sync) costs an extra full fp32 copy of the model in memory.
    # (layered_summon=True would lower the peak further but fails on a single GPU: FSDP NO_SHARD + offload_to_cpu.)
    EXTRA+=(actor_rollout_ref.rollout.load_format=safetensors)
fi
if [ "$ENABLE_THINKING" != unset ]; then
    EXTRA+=(+data.apply_chat_template_kwargs.enable_thinking="$ENABLE_THINKING")
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$DATA/rl_$MODE/$MODE/train.parquet" \
    data.val_files="$DATA/rl_$MODE/$MODE/val.parquet" \
    data.train_batch_size="${TRAIN_BATCH:-64}" \
    data.max_prompt_length="$PROMPT_LEN" \
    data.max_response_length="$RESP_LEN" \
    data.filter_overlong_prompts=False \
    data.truncation=left \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="$INIT" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR:-1e-6}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH:-64}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${TOKENS_PER_GPU:-16384}" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef="${KL_COEF:-0.001}" \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.checkpoint.save_contents='["model","optimizer","extra","hf_model"]' \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n="${ROLLOUT_N:-8}" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_UTIL:-0.45}" \
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN:-$((PROMPT_LEN + RESP_LEN))}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${TOKENS_PER_GPU:-16384}" \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG:-$ROOT/configs/search_tool.yaml}" \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=4000 \
    actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side=right \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$ROOT/configs/agent_loops.yaml" \
    actor_rollout_ref.rollout.agent.default_agent_loop="$AGENT" \
    actor_rollout_ref.rollout.agent.num_workers="${AGENT_WORKERS:-8}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${TOKENS_PER_GPU:-16384}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    trainer.critic_warmup=0 \
    trainer.logger="$LOGGER" \
    trainer.project_name=memsearch \
    trainer.experiment_name="grpo_$MODE" \
    trainer.default_local_dir="$CKPT/grpo_$MODE" \
    trainer.n_gpus_per_node="$NGPUS" \
    trainer.nnodes=1 \
    trainer.save_freq="${SAVE_FREQ:-20}" \
    trainer.test_freq="${TEST_FREQ:-10}" \
    trainer.max_actor_ckpt_to_keep=3 \
    trainer.total_epochs="${TOTAL_EPOCHS:-2}" \
    trainer.validation_data_dir="$OUT/grpo_${MODE}_val" \
    ray_kwargs.ray_init.runtime_env.py_executable=null \
    "${EXTRA[@]}" "${@:2}"
