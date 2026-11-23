#!/bin/bash
# Run ON A JEAN-ZAY LOGIN NODE (they reach the internet, the compute nodes do not): upload the offline W&B runs the
# jobs wrote to runs/wandb_offline. Needs `wandb login` once on the login node. Safe to repeat: synced runs are skipped.
#   bash cluster/jeanzay/wandb_sync.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/jeanzay/config.sh
jz_modules
export WANDB_MODE=online
shopt -s nullglob
runs=(runs/wandb_offline/wandb/offline-run-*)
[ "${#runs[@]}" -gt 0 ] || { echo "no offline runs in runs/wandb_offline/wandb"; exit 0; }
.venv/bin/python -m wandb sync --skip-synced "${runs[@]}"
