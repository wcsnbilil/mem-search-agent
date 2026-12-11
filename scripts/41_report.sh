#!/usr/bin/env bash
# Build the comparison tables and a bad-case report per run.
# Usage: bash scripts/41_report.sh base_full sft_full sft_memory grpo_full grpo_memory
set -euo pipefail
source "$(dirname "$0")/env.sh"

python -m memsearch.eval.compare --out-dir "$OUT/eval" --runs "$@" \
    --report "$OUT/eval/report.md" --plot "$OUT/eval/scaling.png"

for run in "$@"; do
    for f in "$OUT/eval/$run"/scaling/k1.trajs.jsonl "$OUT/eval/$run"/scaling/k8.trajs.jsonl; do
        [ -f "$f" ] || continue
        python -m memsearch.eval.badcase --trajs "$f" \
            --report "$OUT/badcase/${run}_$(basename "$f" .trajs.jsonl).md" --examples 5 > /dev/null
    done
done
echo "report: $OUT/eval/report.md ; bad cases: $OUT/badcase/"
