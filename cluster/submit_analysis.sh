#!/bin/bash
# Submit the offline analyses (layers, weights, speculate) of one or more run directories, from the project root.
#   bash cluster/submit_analysis.sh runs/fineweb_2b_completep runs/fineweb_2b_standard
# Reads the latest full checkpoint of each run, so it also works on a run that is still training.
# Results: <run>/analysis/*.json; plot them on the laptop with python -m depthlab plot.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
check_user

[ "$#" -ge 1 ] || { echo "usage: $0 RUN_DIR [RUN_DIR ...]" >&2; exit 2; }
for run_dir in "$@"; do
  [ -f "$run_dir/latest.json" ] || { echo "no checkpoint in $run_dir" >&2; exit 2; }
done

SBATCH_ARGS=(
  --job-name="depthlab_analysis" \
  --partition="$CLUSTER_PARTITION" \
  --cpus-per-task="$CLUSTER_CPUS" \
  --time="${ANALYSIS_TIME:-04:00:00}" \
  --output="logs/cluster/%x.%j.out" \
  --error="logs/cluster/%x.%j.out" \
  --export="ALL,ANALYSIS_RUNS=$(IFS=:; echo "$*")"   # colon-separated: --export splits on commas
)
[ -n "$CLUSTER_GRES" ] && SBATCH_ARGS+=(--gres="$CLUSTER_GRES")
sbatch "${SBATCH_ARGS[@]}" cluster/sbatch/depth_analysis.sbatch
