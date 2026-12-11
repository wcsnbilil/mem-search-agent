#!/usr/bin/env bash
# Stage 5: evaluation. Usage: bash scripts/40_eval.sh <run-name> memory|full
# Requires the retrieval service, and script 03 serving the model under evaluation. Examples:
#   bash scripts/03_serve_model.sh                         && bash scripts/40_eval.sh base_full full
#   bash scripts/03_serve_model.sh <grpo_memory hf dir>    && bash scripts/40_eval.sh grpo_memory memory
# --max-context-tokens models a real context-window limit: an episode whose prompt exceeds it is scored as an
# overflow. This mostly affects full mode at large k, so report the value alongside the results.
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
