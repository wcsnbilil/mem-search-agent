#!/usr/bin/env bash
# 启动检索服务（常驻，放 tmux / nohup 里）。E5 编码器很小，放 CPU 也行；有空闲显存时会自动用 GPU。
# 想把编码器固定在 CPU：CUDA_VISIBLE_DEVICES="" bash scripts/02_launch_retriever.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

INDEX=${INDEX:-$WIKI_DIR/e5_ivf_sq8.index}
python -m memsearch.retrieval.server --backend dense \
    --index-path "$INDEX" --corpus-path "$WIKI_DIR/wiki-18.jsonl" \
    --model-path "$E5_PATH" --nprobe "${NPROBE:-64}" --topk 3 --port "$RETRIEVER_PORT"
# 自检：curl -s localhost:8000/retrieve -H 'content-type: application/json' -d '{"queries":["capital of France"],"topk":3}'
