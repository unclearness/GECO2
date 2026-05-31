#!/usr/bin/env bash
# GeCo2 setup for Ubuntu/Linux (uv-based).
#
# Prerequisites:
#   - uv (https://docs.astral.sh/uv/)
#   - NVIDIA CUDA Toolkit matching the torch build (cu128 -> CUDA 12.8), e.g.
#     /usr/local/cuda-12.8, plus a C++ compiler (gcc) to build the CUDA op.
#
# If the CUDA op build fails, GeCo2 still runs via the pure-PyTorch fallback
# (slower).
#
# Usage:  bash scripts/setup.sh
set -euo pipefail

# Run from the repository root regardless of where the script is invoked.
cd "$(dirname "$0")/.."

echo "==> uv sync (installs torch cu128 + deps)"
uv sync
uv pip install ninja >/dev/null   # faster, more reliable extension builds

echo "==> Building Deformable-DETR MSDeformAttn CUDA op"
# Point CUDA_HOME at the toolkit matching torch (e.g. cu128 -> 12.8) if present.
TORCH_CUDA="$(uv run python -c 'import torch;print(torch.version.cuda)' | tr -d '[:space:]')"
if [ -d "/usr/local/cuda-${TORCH_CUDA}" ]; then
    export CUDA_HOME="/usr/local/cuda-${TORCH_CUDA}"
    export PATH="${CUDA_HOME}/bin:${PATH}"
    echo "    using CUDA_HOME=${CUDA_HOME}"
elif [ -d "/usr/local/cuda" ]; then
    export CUDA_HOME="/usr/local/cuda"
fi
# Build is best-effort: a failure here is non-fatal thanks to the runtime fallback.
if ! uv pip install --no-build-isolation --no-cache ./Deformable-DETR/models/ops; then
    echo "WARNING: CUDA op build failed - GeCo2 will use the pure-PyTorch fallback." >&2
fi

echo "==> Copying ops package into models/ops"
rm -rf ./models/ops
cp -rf ./Deformable-DETR/models/ops ./models/ops

echo "==> Done. Verify with:"
echo '   uv run python -c "import torch;print(torch.__version__, torch.cuda.is_available())"'
