#!/usr/bin/env bash
# Stage 1: build SFT data. Requires the retrieval service (02) and the base model server (03) to be running.
#   A. Run the base model 4 times per question and drop questions that are too easy.
#   B. Compose the remaining questions into multi-objective tasks.
#   C. Have the teacher solve the tasks in the retrieval environment; keep only fully correct, well-formed trajectories.
#   D. Convert trajectories into SFT parquet for both memory and full modes.
set -euo pipefail
source "$(dirname "$0")/env.sh"

N_PER_SOURCE=${N_PER_SOURCE:-6000}       # questions per dataset scored for base-model pass rate
N_SFT_TASKS=${N_SFT_TASKS:-6000}         # tasks sent to the teacher (assuming 40-60% acceptance, ~3000 trajectories)
STUDENT_ARGS=(--backend template --base-url "$SERVE_URL" --model student --tokenizer "$MODEL_PATH"
              --enable-thinking "$ENABLE_THINKING" --retriever-url "$RETRIEVER_URL")

mkdir -p "$DATA/pools" "$DATA/passrate" "$DATA/tasks" "$DATA/teacher"
for src in hotpotqa 2wikimultihopqa musique; do
    # Sample with a fixed seed so reruns see the same questions.
    python - <<PY
import json, random
rows = [json.loads(l) for l in open("$DATA/raw/$src/train.jsonl")]
random.Random(0).shuffle(rows)
half = len(rows) // 2          # first half for SFT, second half for RL, so the two stages never share questions
open("$DATA/pools/${src}_sft_cand.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:min($N_PER_SOURCE, half)])
open("$DATA/pools/${src}_rl_cand.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[half:half + $N_PER_SOURCE])
PY
    # A. Base-model pass rate.
    python -m memsearch.data.passrate run --pool "$DATA/pools/${src}_sft_cand.jsonl" --n-samples 4 \
        --mode full --temperature 1.0 --out "$DATA/passrate/base_${src}.jsonl" "${STUDENT_ARGS[@]}"
    python -m memsearch.data.passrate select --inp "$DATA/passrate/base_${src}.jsonl" \
        --min 0.0 --max 0.75 --out "$DATA/pools/${src}_sft.jsonl"
done

# B. Compose tasks with k = 1..4.
python -m memsearch.data.compose --pools "$DATA"/pools/{hotpotqa,2wikimultihopqa,musique}_sft.jsonl \
    --k-dist 1:0.2,2:0.4,3:0.2,4:0.2 --n "$N_SFT_TASKS" --prefix sft --out "$DATA/tasks/sft_tasks.jsonl"

# C. Teacher trajectories (memory mode).
python -m memsearch.data.gen_teacher --tasks "$DATA/tasks/sft_tasks.jsonl" --out "$DATA/teacher/trajs.jsonl" \
    --backend "${TEACHER_BACKEND:-chat}" --base-url "$TEACHER_URL" --model "$TEACHER_MODEL" --temperature 0.7 \
    --max-tokens "${TEACHER_MAX_TOKENS:-768}" \
    --mode memory --retriever-url "$RETRIEVER_URL" --concurrency "${TEACHER_CONCURRENCY:-16}"

# D. SFT parquet
python -m memsearch.data.build_sft --trajs "$DATA/teacher/trajs.jsonl" --out-dir "$DATA/sft"
