#!/bin/bash
# Run ON A JEAN-ZAY LOGIN NODE, from $WORK/$JZ_DIR:   bash cluster/jeanzay/setup_env.sh
# 1. Storage: data/ and runs/ become symlinks to $SCRATCH/$JZ_SCRATCH_DIR (large, not backed up, files unused for a
#    while are purged: fetch the metrics back, cluster/jeanzay/fetch.sh). Code, configs, logs and .venv stay on $WORK.
# 2. Python: a venv on top of the IDRIS PyTorch module (--system-site-packages: the module's torch, CUDA and NCCL are
#    used as they are), plus depthlab and whatever of its requirements the module lacks (pip, from the login node:
#    the compute nodes have no internet). Safe to re-run; delete .venv to rebuild it after changing JZ_MODULES.
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/jeanzay/config.sh
jz_require JZ_MODULES
: "${WORK:?not on Jean-Zay (\$WORK is unset)}" "${SCRATCH:?\$SCRATCH is unset}"

echo "== storage"
S="$SCRATCH/$JZ_SCRATCH_DIR"
mkdir -p "$S/data" "$S/runs" logs/cluster
for d in data runs; do
  if [ -L "$d" ]; then
    echo "$d -> $(readlink "$d")"
  elif [ -e "$d" ]; then
    echo "$d is a real directory on \$WORK; move its content to $S/$d and remove it, then re-run" >&2; exit 1
  else
    ln -s "$S/$d" "$d" && echo "$d -> $S/$d"
  fi
done

echo "== modules: $JZ_MODULES"
jz_modules
module list 2>&1 | sed 's/^/   /'
if [ ! -x .venv/bin/python ]; then
  python -m venv --system-site-packages .venv
fi
# Installed only if the module does not already satisfy them (torch, numpy are the module's).
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e . pyyaml tqdm pytest
.venv/bin/python - <<'EOF'
import platform, torch, numpy, tokenizers, wandb, depthlab
print(platform.node(), "| python", platform.python_version(), "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| numpy", numpy.__version__, "| tokenizers", tokenizers.__version__, "| wandb", wandb.__version__)
assert tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4), "depthlab needs torch >= 2.4"
EOF
echo "== environment ready. Next: corpus (cluster/jeanzay/stage_data.sh, from the laptop), then"
echo "   bash cluster/jeanzay/preflight.sh --smoke"
