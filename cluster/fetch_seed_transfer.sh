#!/bin/bash
# Run ON YOUR LAPTOP: copy the seed-transfer campaign's small outputs back from the cluster (no checkpoints):
# per-run metrics.jsonl / status.json / config.json / param_report.*, results/seed_transfer/ (init Monte-Carlo,
# summaries), configs generated on the cluster (never overwriting local ones) and the seedtr_* job logs.
#   bash cluster/fetch_seed_transfer.sh
# One SSH connection is shared by every rsync, so the password is asked once.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
check_user
SRC="${CLUSTER_USER}@${CLUSTER_HOST}:${REMOTE_DIR}"
SOCKET="/tmp/seedtr-%C"  # %C = hash of the connection; macOS $TMPDIR is too long for a Unix socket path
RSH="ssh -o ControlMaster=auto -o ControlPath=$SOCKET -o ControlPersist=120"
mkdir -p runs/seed_transfer results/seed_transfer configs/seed_transfer logs/cluster

rsync -av -e "$RSH" --prune-empty-dirs --include='*/' --include='metrics.jsonl' --include='status.json' \
  --include='config.json' --include='param_report.*' --exclude='*' "$SRC/runs/seed_transfer/" runs/seed_transfer/
rsync -av -e "$RSH" "$SRC/results/seed_transfer/" results/seed_transfer/ || echo "(no results/seed_transfer on the cluster yet)"
rsync -av -e "$RSH" --ignore-existing "$SRC/configs/seed_transfer/" configs/seed_transfer/
rsync -av -e "$RSH" --include='seedtr_*' --exclude='*' "$SRC/logs/cluster/" logs/cluster/
ssh -o ControlPath="$SOCKET" -O exit "${CLUSTER_USER}@${CLUSTER_HOST}" 2>/dev/null || true
echo "done: runs/seed_transfer, results/seed_transfer, configs/seed_transfer, logs/cluster/seedtr_*"
