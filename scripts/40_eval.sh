#!/usr/bin/env bash
# 阶段 5：评测。用法：bash scripts/40_eval.sh <run-name> memory|full
# 前置：检索服务已启动；03 脚本起的是要评测的那个模型。
#   例：bash scripts/03_serve_model.sh                      然后  bash scripts/40_eval.sh base_full full
#       bash scripts/03_serve_model.sh <grpo_memory 的 hf 目录> 然后  bash scripts/40_eval.sh grpo_memory memory
# full 模式设了 max-context-tokens：超过就判定上下文溢出，模拟真实窗口限制（默认 = 训练时见过的最大长度的约 2 倍）。
set -euo pipefail
source "$(dirname "$0")/env.sh"

RUN=${1:?usage: 40_eval.sh <run-name> memory|full}
MODE=${2:?usage: 40_eval.sh <run-name> memory|full}

if [ ! -d "$DATA/eval/single" ]; then
    python -m memsearch.eval.make_sets --raw "$DATA/raw" --out "$DATA/eval" \
        --n-per-dataset "${N_PER_DATASET:-500}" --n-scaling "${N_SCALING:-320}"
fi

python -m memsearch.eval.run_eval --run-name "$RUN" --mode "$MODE" \
    --tasks "$DATA"/eval/single/*.jsonl "$DATA"/eval/scaling/*.jsonl \
    --backend template --base-url "$SERVE_URL" --model student --tokenizer "$MODEL_PATH" \
    --enable-thinking "$ENABLE_THINKING" --temperature 0 --max-tokens 512 \
    --retriever-url "$RETRIEVER_URL" --max-context-tokens "${MAX_CONTEXT_TOKENS:-24000}" \
    --out-dir "$OUT/eval" --concurrency "${EVAL_CONCURRENCY:-64}"
