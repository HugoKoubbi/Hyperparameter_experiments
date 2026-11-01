#!/bin/bash
# Submit a depthlab training run from the project root.
#   bash cluster/submit_depth.sh configs/smoke_cpu.json runs/cluster_smoke
#   bash cluster/submit_depth.sh --resume runs/cluster_smoke
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
check_user

resume=0
if [ "${1:-}" = "--resume" ]; then
  resume=1
  shift
fi

if [ "$resume" = "1" ]; then
  [ "$#" -eq 1 ] || { echo "usage: $0 --resume RUN_DIR" >&2; exit 2; }
  config=""
  run_dir="$1"
else
  [ "$#" -eq 2 ] || { echo "usage: $0 CONFIG RUN_DIR" >&2; exit 2; }
  config="$1"
  run_dir="$2"
  [ -f "$config" ] || { echo "config not found: $config" >&2; exit 2; }
fi

export_args="DEPTH_RESUME=$resume,DEPTH_RUN_DIR=$run_dir"
[ "$resume" = "1" ] || export_args+=",DEPTH_CONFIG=$config"

SBATCH_ARGS=(
  --job-name="depthlab_$(basename "$run_dir")" \
  --partition="$CLUSTER_PARTITION" \
  --cpus-per-task="$CLUSTER_CPUS" \
  --time="$CLUSTER_TIME" \
  --signal=B:USR1@300 \
  --output="logs/cluster/%x.%j.out" \
  --error="logs/cluster/%x.%j.out" \
  --export="ALL,$export_args"
)
[ -n "$CLUSTER_GRES" ] && SBATCH_ARGS+=(--gres="$CLUSTER_GRES")
# CLUSTER_DEPENDENCY=<jobid>: start only after that job ended successfully (used by submit_chain.sh)
[ -n "${CLUSTER_DEPENDENCY:-}" ] && SBATCH_ARGS+=(--dependency="afterok:$CLUSTER_DEPENDENCY" --kill-on-invalid-dep=yes)
sbatch "${SBATCH_ARGS[@]}" cluster/sbatch/depth_train.sbatch
