#!/usr/bin/env bash
# Download QA data, the Wikipedia corpus and E5 index, and the models. Needs at least 150GB of free disk.
set -euo pipefail
source "$(dirname "$0")/env.sh"

python -m memsearch.data.download qa --out "$DATA/raw"
python -m memsearch.data.download wiki --out "$WIKI_DIR"

# The prebuilt Flat index is about 64GB and exact search over it needs a GPU. Converted to IVF-SQ8 (about 16GB)
# it searches in milliseconds on CPU, leaving the GPU to the model during training.
# The conversion is CPU-only and needs at least 32GB of RAM.
if [ ! -f "$WIKI_DIR/e5_ivf_sq8.index" ]; then
    python -m memsearch.retrieval.build_index convert \
        --src "$WIKI_DIR/e5_Flat.index" --out "$WIKI_DIR/e5_ivf_sq8.index" --factory "IVF16384,SQ8"
fi

python - <<PY
from huggingface_hub import snapshot_download
for repo in ["$MODEL_PATH", "$E5_PATH"]:
    print("downloading", repo); snapshot_download(repo)
PY
