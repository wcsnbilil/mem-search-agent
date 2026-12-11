#!/usr/bin/env bash
# 阶段 1：造 SFT 数据。前置：检索服务（02）和基座模型服务（03）都已启动。
#   步骤 A  基座模型做每道题 4 次，按通过率筛掉太简单的题
#   步骤 B  把筛后的题拼成多目标任务
#   步骤 C  教师模型在检索环境里做题，只留全对且格式合法的轨迹
#   步骤 D  轨迹转成 memory / full 两种 SFT parquet
set -euo pipefail
source "$(dirname "$0")/env.sh"

N_PER_SOURCE=${N_PER_SOURCE:-6000}       # 每个数据集抽多少题去测基座通过率
N_SFT_TASKS=${N_SFT_TASKS:-6000}         # 送给教师的任务数（接受率按 40~60% 估，最后约 3000 条轨迹）
STUDENT_ARGS=(--backend template --base-url "$SERVE_URL" --model student --tokenizer "$MODEL_PATH"
              --enable-thinking "$ENABLE_THINKING" --retriever-url "$RETRIEVER_URL")

mkdir -p "$DATA/pools" "$DATA/passrate" "$DATA/tasks" "$DATA/teacher"
for src in hotpotqa 2wikimultihopqa musique; do
    # 固定随机种子抽样，保证重跑时是同一批题
    python - <<PY
import json, random
rows = [json.loads(l) for l in open("$DATA/raw/$src/train.jsonl")]
random.Random(0).shuffle(rows)
half = len(rows) // 2          # 前一半留给 SFT，后一半留给 RL，两个阶段的题不重叠
open("$DATA/pools/${src}_sft_cand.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:min($N_PER_SOURCE, half)])
open("$DATA/pools/${src}_rl_cand.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[half:half + $N_PER_SOURCE])
PY
    # A. 基座通过率
    python -m memsearch.data.passrate run --pool "$DATA/pools/${src}_sft_cand.jsonl" --n-samples 4 \
        --mode full --temperature 1.0 --out "$DATA/passrate/base_${src}.jsonl" "${STUDENT_ARGS[@]}"
    python -m memsearch.data.passrate select --inp "$DATA/passrate/base_${src}.jsonl" \
        --min 0.0 --max 0.75 --out "$DATA/pools/${src}_sft.jsonl"
done

# B. 拼任务：k=1~4
python -m memsearch.data.compose --pools "$DATA"/pools/{hotpotqa,2wikimultihopqa,musique}_sft.jsonl \
    --k-dist 1:0.2,2:0.4,3:0.2,4:0.2 --n "$N_SFT_TASKS" --prefix sft --out "$DATA/tasks/sft_tasks.jsonl"

# C. 教师轨迹（memory 模式）
python -m memsearch.data.gen_teacher --tasks "$DATA/tasks/sft_tasks.jsonl" --out "$DATA/teacher/trajs.jsonl" \
    --backend chat --base-url "$TEACHER_URL" --model "$TEACHER_MODEL" --temperature 0.7 --max-tokens 768 \
    --mode memory --retriever-url "$RETRIEVER_URL" --concurrency "${TEACHER_CONCURRENCY:-16}"

# D. SFT parquet
python -m memsearch.data.build_sft --trajs "$DATA/teacher/trajs.jsonl" --out-dir "$DATA/sft"
