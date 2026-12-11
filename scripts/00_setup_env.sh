#!/usr/bin/env bash
# 一次性环境安装（租到机器后先跑这个）。建议 Python 3.10~3.12、CUDA 12.x 的镜像。
# verl 固定到写代码时核对过接口的那个 commit，避免上游改接口后脚本失效。
set -euo pipefail
source "$(dirname "$0")/env.sh"

VERL_COMMIT=${VERL_COMMIT:-bb7ae42ac4a935d43973ac60b1470db97e08dc49}
VERL_DIR=${VERL_DIR:-$ROOT/../verl}

if [ ! -d "$VERL_DIR" ]; then
    git clone https://github.com/volcengine/verl.git "$VERL_DIR"
fi
git -C "$VERL_DIR" fetch --depth 1 origin "$VERL_COMMIT" && git -C "$VERL_DIR" checkout "$VERL_COMMIT"

# verl + vLLM 推理后端（会一并装好匹配版本的 torch）。verl 也支持 `uv sync --extra fsdp --extra vllm`，见其 README。
pip install -e "$VERL_DIR[vllm,gpu]" || pip install -e "$VERL_DIR[vllm]"
pip install einops cachetools

# 本项目 + 检索 / 数据 / 测试依赖
pip install -e "$ROOT[retrieval,pipeline,test]"

# 装完先跑一遍 CPU 测试，确认 verl 接口和本项目对得上
cd "$ROOT" && python -m pytest -q
