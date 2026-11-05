#!/bin/bash
# Submit the depth-compression experiment (docs/depth_compression.md) on one run directory, from the project root.
#   bash cluster/submit_compress.sh runs/fineweb_2b_completep                 # smoke: check, 3 untrained arms, 8-step fit
#   CUTOFF=8 bash cluster/submit_compress.sh runs/fineweb_2b_completep        # blocks [0, 8) kept intact
#   STAGE=pilot bash cluster/submit_compress.sh runs/fineweb_2b_completep     # proposed pilot: 1M calibration tokens
# Results: <run>/compression/cut<K>_g2_<pattern>/{check.json,baseline,smoke_fit,smoke_evaluate | pilot_fit};
# fetch them with: rsync -av --include 'compression/***' --exclude '*' <cluster>:Run_Ceremade/<run>/ <run>/
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
check_user

[ "$#" -eq 1 ] || { echo "usage: $0 RUN_DIR" >&2; exit 2; }
[ -f "$1/latest.json" ] || { echo "no checkpoint in $1" >&2; exit 2; }
STAGE="${STAGE:-smoke}"
case "$STAGE" in smoke|pilot) ;; *) echo "STAGE must be smoke or pilot" >&2; exit 2 ;; esac

SBATCH_ARGS=(
  --job-name="depthlab_compress_$STAGE" \
  --partition="$CLUSTER_PARTITION" \
  --cpus-per-task="$CLUSTER_CPUS" \
  --time="${COMPRESS_TIME:-01:00:00}" \
  --output="logs/cluster/%x.%j.out" \
  --error="logs/cluster/%x.%j.out" \
  --export="ALL,COMPRESS_RUN=$1,STAGE=$STAGE,CUTOFF=${CUTOFF:-0},PATTERN=${PATTERN:-first}"
)
[ -n "$CLUSTER_GRES" ] && SBATCH_ARGS+=(--gres="$CLUSTER_GRES")
mkdir -p logs/cluster
sbatch "${SBATCH_ARGS[@]}" cluster/sbatch/depth_compress.sbatch
