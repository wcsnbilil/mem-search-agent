#!/usr/bin/env bash
# 阶段 3：造 RL 数据。前置：检索服务已启动，且 03 脚本起的是【SFT 后】的模型：
#   bash scripts/03_serve_model.sh $(find checkpoints/sft_memory -type d -name huggingface | sort -V | tail -1)
# 用法：bash scripts/30_build_rl_data.sh memory|full
# 只留 SFT 模型 "有时对有时错" 的题：全对或全错的题在 GRPO 里优势恒为 0，白烧算力。
set -euo pipefail
source "$(dirname "$0")/env.sh"

MODE=${1:?usage: 30_build_rl_data.sh memory|full}
N_RL_TASKS=${N_RL_TASKS:-4000}
N_VAL_TASKS=${N_VAL_TASKS:-200}
STUDENT_ARGS=(--backend template --base-url "$SERVE_URL" --model student --tokenizer "$MODEL_PATH"
              --enable-thinking "$ENABLE_THINKING" --retriever-url "$RETRIEVER_URL")

for src in hotpotqa 2wikimultihopqa musique; do
    python -m memsearch.data.passrate run --pool "$DATA/pools/${src}_rl_cand.jsonl" --n-samples 4 \
        --mode "$MODE" --temperature 1.0 --out "$DATA/passrate/sft_${MODE}_${src}.jsonl" "${STUDENT_ARGS[@]}"
    python -m memsearch.data.passrate select --inp "$DATA/passrate/sft_${MODE}_${src}.jsonl" \
        --min 0.01 --max 0.99 --out "$DATA/pools/${src}_rl_${MODE}.jsonl"
done

python -m memsearch.data.compose --pools "$DATA"/pools/{hotpotqa,2wikimultihopqa,musique}_rl_"$MODE".jsonl \
    --k-dist 1:0.2,2:0.4,3:0.2,4:0.2 --n "$N_RL_TASKS" --prefix "rl-$MODE" --out "$DATA/tasks/rl_${MODE}_train.jsonl"
python -m memsearch.data.build_rl --tasks "$DATA/tasks/rl_${MODE}_train.jsonl" --split train --out-dir "$DATA/rl_$MODE"

# 验证集：dev 里固定抽，k=1/2/4 各一些，训练过程中看曲线用（不参与最终评测）
python -m memsearch.data.compose --pools "$DATA"/raw/{hotpotqa,2wikimultihopqa,musique}/dev.jsonl --per-pool 300 \
    --k-dist 1:0.34,2:0.33,4:0.33 --n "$N_VAL_TASKS" --max-reuse 1 --seed 7 --prefix rl-val \
    --out "$DATA/tasks/rl_val.jsonl"
python -m memsearch.data.build_rl --tasks "$DATA/tasks/rl_val.jsonl" --split val --out-dir "$DATA/rl_$MODE"
