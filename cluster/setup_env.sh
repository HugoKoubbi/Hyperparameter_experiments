#!/bin/bash
# Run ON THE CLUSTER login node, from the project dir:   bash cluster/setup_env.sh
# Creates .venv (Python 3.12 via uv, no root needed) with a CUDA build of PyTorch that matches the
# GPU nodes' driver, then the pinned requirements. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv > /dev/null; then
  echo "== installing uv into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [ "$TORCH_CUDA" = "auto" ]; then
  if command -v nvidia-smi > /dev/null; then
    DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  else
    echo "== no GPU on this node; asking a GPU node for its driver version (srun, ~1 min)"
    DRV=$(srun --gres=gpu:1 -c 1 --time=00:05:00 ${PARTITION:+--partition=$PARTITION} \
          nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  fi
  MAJOR=${DRV%%.*}
  if [ "$MAJOR" -ge 525 ]; then TORCH_CUDA=cu121; elif [ "$MAJOR" -ge 450 ]; then TORCH_CUDA=cu118; else
    echo "NVIDIA driver $DRV is too old for PyTorch $TORCH_VERSION (needs >= 450)." >&2; exit 1; fi
  echo "== driver $DRV -> torch $TORCH_VERSION+$TORCH_CUDA"
fi

uv venv --python "$PYTHON_VERSION" .venv
uv pip install --python .venv/bin/python "torch==${TORCH_VERSION}" --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
uv pip install --python .venv/bin/python -r cluster/requirements.txt
uv pip install --python .venv/bin/python -e .
uv pip list --python .venv/bin/python 2>/dev/null | grep -iE "^(torch|transformers|numpy|datasets) "
# Do not import NumPy here: the login VM's CPU lacks x86-64-v2, which NumPy >= 2.4 requires.
# Test the imports on a compute node instead (that is where the jobs run).
echo "== import test on a compute node (srun)"
srun -c 1 -t 00:05:00 ${PARTITION:+--partition=$PARTITION} .venv/bin/python -c "
import platform, torch, transformers, numpy, datasets
print(platform.node(), '| torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers',
      transformers.__version__, '| numpy', numpy.__version__, '| datasets', datasets.__version__)"
echo "== environment ready. Next: bash cluster/download_models.sh (or sync the HF cache from your laptop)"
