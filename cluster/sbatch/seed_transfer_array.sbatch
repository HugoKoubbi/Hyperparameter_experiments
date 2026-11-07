#!/bin/bash
# One task of a seed-transfer campaign array, submitted by cluster/seed_transfer.py --submit.
# Line SLURM_ARRAY_TASK_ID + 1 of $CAMPAIGN_RUNS is "<config>\t<run_dir>". A completed or diverged run exits at
# once, a run with a checkpoint resumes, a new run starts; a run directory without a checkpoint is an error.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source cluster/config.sh

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CLUSTER_CPUS}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

PY="$PWD/.venv/bin/python"
test -x "$PY" || { echo "missing cluster environment: run cluster/setup_env.sh" >&2; exit 1; }

line=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?} + 1))p" "${CAMPAIGN_RUNS:?}")
config=$(printf '%s' "$line" | cut -f1)
run_dir=$(printf '%s' "$line" | cut -f2)
[ -n "$config" ] && [ -n "$run_dir" ] || { echo "no line $SLURM_ARRAY_TASK_ID in $CAMPAIGN_RUNS" >&2; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: $config -> $run_dir"
echo "node $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo none)"

status=$(sed -n 's/.*"status": "\([a-z]*\)".*/\1/p' "$run_dir/status.json" 2>/dev/null || true)
case "$status" in
  completed|diverged) echo "run already $status: $run_dir"; exit 0 ;;
esac
if [ -f "$run_dir/latest.json" ]; then
  exec "$PY" -m depthlab train --run-dir "$run_dir" --resume
fi
if [ -e "$run_dir" ]; then
  echo "$run_dir exists without a checkpoint (status: ${status:-none}); delete it to restart this run" >&2
  exit 1
fi
test -f "$config" || { echo "config not found: $config" >&2; exit 1; }
mkdir -p "$(dirname "$run_dir")"
exec "$PY" -m depthlab train --config "$config" --run-dir "$run_dir"
