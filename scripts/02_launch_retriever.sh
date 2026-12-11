#!/usr/bin/env bash
# Start the retrieval service. Long-running: launch it under tmux or nohup.
# The E5 encoder is small enough for CPU and uses a GPU automatically when one is visible.
# To pin the encoder to CPU: CUDA_VISIBLE_DEVICES="" bash scripts/02_launch_retriever.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

INDEX=${INDEX:-$WIKI_DIR/e5_ivf_sq8.index}
python -m memsearch.retrieval.server --backend dense \
    --index-path "$INDEX" --corpus-path "$WIKI_DIR/wiki-18.jsonl" \
    --model-path "$E5_PATH" --nprobe "${NPROBE:-64}" --topk 3 --port "$RETRIEVER_PORT"
# Sanity check: curl -s localhost:8000/retrieve -H 'content-type: application/json' -d '{"queries":["capital of France"],"topk":3}'
