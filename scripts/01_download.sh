#!/usr/bin/env bash
# 下载问答数据、维基语料 + E5 索引、模型。磁盘至少留 150GB。
set -euo pipefail
source "$(dirname "$0")/env.sh"

python -m memsearch.data.download qa --out "$DATA/raw"
python -m memsearch.data.download wiki --out "$WIKI_DIR"

# 现成的 Flat 索引约 64GB，暴力检索要放 GPU。转成 IVF-SQ8（约 16GB）后 CPU 就能毫秒级检索，
# 训练时 GPU 全留给模型。转换是纯 CPU 操作，约 30~60 分钟，需要 ≥32GB 内存。
if [ ! -f "$WIKI_DIR/e5_ivf_sq8.index" ]; then
    python -m memsearch.retrieval.build_index convert \
        --src "$WIKI_DIR/e5_Flat.index" --out "$WIKI_DIR/e5_ivf_sq8.index" --factory "IVF16384,SQ8"
fi

python - <<PY
from huggingface_hub import snapshot_download
for repo in ["$MODEL_PATH", "$E5_PATH"]:
    print("downloading", repo); snapshot_download(repo)
PY
