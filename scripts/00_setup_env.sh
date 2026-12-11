#!/usr/bin/env bash
# One-time environment setup. Run this first on a new machine. Expects Python 3.10-3.12 and CUDA 12.x.
# verl is pinned to the commit this code was validated against, so upstream API changes cannot break the scripts.
set -euo pipefail
source "$(dirname "$0")/env.sh"

VERL_COMMIT=${VERL_COMMIT:-bb7ae42ac4a935d43973ac60b1470db97e08dc49}
VERL_DIR=${VERL_DIR:-$ROOT/../verl}

if [ ! -d "$VERL_DIR" ]; then
    git clone https://github.com/volcengine/verl.git "$VERL_DIR"
fi
git -C "$VERL_DIR" fetch --depth 1 origin "$VERL_COMMIT" && git -C "$VERL_DIR" checkout "$VERL_COMMIT"

# verl plus the vLLM rollout backend (pulls a matching torch). verl also supports `uv sync --extra fsdp --extra vllm`; see its README.
pip install -e "$VERL_DIR[vllm,gpu]" || pip install -e "$VERL_DIR[vllm]"
pip install einops cachetools

# This project, with retrieval / data / test dependencies.
pip install -e "$ROOT[retrieval,pipeline,test]"

# Run the CPU tests to confirm the installed verl matches the interfaces this project relies on.
cd "$ROOT" && python -m pytest -q
