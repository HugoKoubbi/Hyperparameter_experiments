#!/bin/bash
# Run ON A JEAN-ZAY LOGIN NODE, from $WORK/$JZ_DIR. Submits one array over a campaign's runs file (lines
# "<config>\t<run_dir>", as written by cluster/hp_transfer.py, seed_transfer.py, seed_v2.py), one GPU per task, with the
# account, constraint, QoS and modules of cluster/jeanzay/config.sh. hp_transfer.py --cluster jeanzay --submit calls it.
#   bash cluster/jeanzay/submit_array.sh <runs.tsv> <job-name> <time> [<parallel>] [<afterok job id>]
#   e.g. bash cluster/jeanzay/submit_array.sh configs/hp_transfer/xfer100m_w512_jz/runs_jz.tsv xfer_jz 0-04:00:00 16
# DRY_RUN=1 prints the sbatch command without submitting.
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/jeanzay/config.sh
[ "$#" -ge 3 ] || { sed -n '2,7p' "$0" >&2; exit 2; }
TSV=$1 NAME=$2 TIME=$3 PARALLEL=${4:-16} AFTER=${5:-}
jz_require JZ_ACCOUNT JZ_QOS JZ_MODULES
test -s "$TSV" || { echo "no runs file $TSV" >&2; exit 1; }
test -x .venv/bin/python || { echo "no .venv: run cluster/jeanzay/setup_env.sh" >&2; exit 1; }
N=$(grep -c . "$TSV")
mkdir -p logs/cluster
cmd=(sbatch --job-name="$NAME" --account="$JZ_ACCOUNT" -C "$JZ_CONSTRAINT" --qos="$JZ_QOS"
     --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task="$JZ_CPUS" --hint=nomultithread --time="$TIME"
     --array="0-$((N - 1))%$PARALLEL" --signal=B:USR1@300 --output="logs/cluster/%x.%A_%a.out"
     --export="ALL,CAMPAIGN_RUNS=$TSV")
[ -n "$AFTER" ] && cmd+=(--dependency="afterok:$AFTER")
[ -n "$JZ_MAIL" ] && cmd+=(--mail-type=END,FAIL --mail-user="$JZ_MAIL")
cmd+=(cluster/jeanzay/array.sbatch)
echo "${cmd[*]}"
[ "${DRY_RUN:-0}" = 1 ] && exit 0
"${cmd[@]}"
