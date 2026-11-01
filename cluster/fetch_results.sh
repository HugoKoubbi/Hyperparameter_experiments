#!/bin/bash
# Run ON YOUR LAPTOP: copy the cluster's results and job logs back, then rebuild figures and tables.
#   cluster/fetch_results.sh            # fetch + plot + tables
#   cluster/fetch_results.sh --no-plot  # fetch only
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
check_user
SRC="${CLUSTER_USER}@${CLUSTER_HOST}:${REMOTE_DIR}"
mkdir -p results/raw results/profiling logs/cluster
rsync -av --exclude='states' "$SRC/results/raw/" results/raw/
rsync -av "$SRC/logs/cluster/" logs/cluster/
rsync -av "$SRC/results/profiling/" results/profiling/ 2>/dev/null || true   # GPU profiling runs, if any
if [ "${1:-}" != "--no-plot" ]; then
  .venv/bin/python scripts/plot_all.py
  .venv/bin/python scripts/make_tables.py > /dev/null && echo "tables: results/tables.md"
fi
