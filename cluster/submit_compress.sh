#!/bin/bash
# Submit the depth-compression experiment (docs/depth_compression.md) on one run directory, from the project root.
#   bash cluster/submit_compress.sh runs/fineweb_2b_completep                 # smoke: check, 3 untrained arms, 8-step fit
#   CUTOFF=8 bash cluster/submit_compress.sh runs/fineweb_2b_completep        # blocks [0, 8) kept intact
#   STAGE=pilot bash cluster/submit_compress.sh runs/fineweb_2b_completep     # proposed pilot: 1M calibration tokens
#   STAGE=early bash cluster/submit_compress.sh runs/fineweb_2b_completep     # early vs late blocks, scalar gates
#   STAGE=expressive bash cluster/submit_compress.sh runs/fineweb_2b_completep  # channel, lora 8/32, full copies
#   STAGE=combined bash cluster/submit_compress.sh runs/fineweb_2b_completep    # lora 8, full on the early plans
# Results: <run>/compression/cut<K>_g2_<pattern>/{check.json,baseline,smoke_fit,smoke_evaluate | pilot_fit};
# early: <run>/compression/{range0-8_g2_first,range0-8_g2_last,cut8_g2_first,range0-12_g3_first,range0-12_g3_last}/fit;
# expressive: <run>/compression/cut0_g2_first/{fit_channel,fit_lora8,fit_lora32,fit_full};
# combined: <run>/compression/{range0-8_g2_last,range0-12_g3_first}/{fit_lora8,fit_full};
# fetch them with: rsync -av --include 'compression/***' --exclude '*' <cluster>:Run_Ceremade/<run>/ <run>/
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
check_user

[ "$#" -eq 1 ] || { echo "usage: $0 RUN_DIR" >&2; exit 2; }
[ -f "$1/latest.json" ] || { echo "no checkpoint in $1" >&2; exit 2; }
STAGE="${STAGE:-smoke}"
case "$STAGE" in
  smoke|pilot) SCRIPT=cluster/sbatch/depth_compress.sbatch ;;
  early|expressive|combined) SCRIPT=cluster/sbatch/depth_compress_sweep.sbatch ;;
  *) echo "STAGE must be smoke, pilot, early, expressive or combined" >&2; exit 2 ;;
esac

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
sbatch "${SBATCH_ARGS[@]}" "$SCRIPT"
