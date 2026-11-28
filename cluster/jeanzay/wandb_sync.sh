#!/bin/bash
# Run ON A JEAN-ZAY LOGIN NODE (they reach the internet, the compute nodes do not): upload the offline W&B runs the
# jobs wrote to runs/wandb_offline. Needs `wandb login` once on the login node. Safe to repeat: synced runs are skipped.
#   bash cluster/jeanzay/wandb_sync.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/jeanzay/config.sh
jz_modules
export WANDB_MODE=online WANDB_BASE_URL="$JZ_WANDB_HOST"
.venv/bin/python -c "import wandb, sys; sys.exit(0 if wandb.Api(api_key=None).viewer else 1)" >/dev/null 2>&1 \
  || { echo "not logged in to W&B at $JZ_WANDB_HOST: run bash cluster/jeanzay/jz.sh wandb-login from the laptop" >&2; exit 1; }
shopt -s nullglob
runs=(runs/wandb_offline/wandb/offline-run-*)
[ "${#runs[@]}" -gt 0 ] || { echo "no offline runs in runs/wandb_offline/wandb"; exit 0; }
.venv/bin/python -m wandb sync --skip-synced "${runs[@]}"
