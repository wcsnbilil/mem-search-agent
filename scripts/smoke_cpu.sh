#!/usr/bin/env bash
# CPU-only, offline smoke test: runs the whole pipeline end to end on the built-in toy corpus, with a scripted
# policy standing in for the LLM.
# Use it to confirm the data flow still works after a change, and to see what each stage reads and writes.
#   bash scripts/smoke_cpu.sh [workdir, default /tmp/memsearch_smoke]
set -euo pipefail
W=${1:-/tmp/memsearch_smoke}
rm -rf "$W" && mkdir -p "$W"
PY=${PYTHON:-python}
TOY=(--backend toy --retriever-url toy --concurrency 8)

echo "== 0. Toy data"
$PY -m memsearch.data.download toy --out "$W/raw"

echo "== 1. Base pass-rate filter -> compose tasks -> teacher trajectories -> SFT data"
$PY -m memsearch.data.passrate run --pool "$W/raw/toy/train.jsonl" --n-samples 4 --mode full --out "$W/passrate/base.jsonl" "${TOY[@]}"
$PY -m memsearch.data.passrate select --inp "$W/passrate/base.jsonl" --min 0 --max 0.75 --out "$W/pools/sft.jsonl"
$PY -m memsearch.data.compose --pools "$W/pools/sft.jsonl" --k-dist 1:0.3,2:0.4,3:0.3 --n 12 --prefix sft --out "$W/tasks/sft.jsonl"
$PY -m memsearch.data.gen_teacher --tasks "$W/tasks/sft.jsonl" --out "$W/teacher/trajs.jsonl" --n-samples 3 --mode memory "${TOY[@]}"
$PY -m memsearch.data.build_sft --trajs "$W/teacher/trajs.jsonl" --out-dir "$W/sft" --val-ratio 0.2

echo "== 2. RL data: keep only questions that are sometimes right and sometimes wrong"
$PY -m memsearch.data.passrate run --pool "$W/raw/toy/train.jsonl" --n-samples 4 --mode memory --out "$W/passrate/sft.jsonl" "${TOY[@]}"
$PY -m memsearch.data.passrate select --inp "$W/passrate/sft.jsonl" --min 0.01 --max 0.99 --out "$W/pools/rl.jsonl"
$PY -m memsearch.data.compose --pools "$W/pools/rl.jsonl" --k-dist 1:0.5,2:0.5 --n 8 --prefix rl --out "$W/tasks/rl.jsonl"
$PY -m memsearch.data.build_rl --tasks "$W/tasks/rl.jsonl" --split train --out-dir "$W/rl"

echo "== 3. Evaluation (both modes) + comparison table + bad cases"
$PY -m memsearch.eval.make_sets --raw "$W/raw" --out "$W/eval" --datasets toy=dev --n-per-dataset 16 --n-scaling 16
for mode in full memory; do
    $PY -m memsearch.eval.run_eval --run-name "toy_$mode" --mode "$mode" --out-dir "$W/out" \
        --tasks "$W"/eval/single/*.jsonl "$W"/eval/scaling/*.jsonl "${TOY[@]}"
done
$PY -m memsearch.eval.compare --out-dir "$W/out" --runs toy_full toy_memory --report "$W/out/report.md"
$PY -m memsearch.eval.badcase --trajs "$W/out/toy_memory/scaling/k8.trajs.jsonl" --report "$W/out/badcase_k8.md" --examples 2
echo "== smoke test passed, outputs in $W"
