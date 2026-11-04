#!/bin/bash
# Offline analysis of depthlab runs (layers, weights, speculate); submitted by cluster/submit_analysis.sh.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source cluster/config.sh

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CLUSTER_CPUS}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

PY="$PWD/.venv/bin/python"
test -x "$PY" || { echo "missing cluster environment: run cluster/setup_env.sh" >&2; exit 1; }

IFS=: read -ra runs <<< "${ANALYSIS_RUNS:?}"
for run in "${runs[@]}"; do
  echo "== $run"
  "$PY" -m depthlab layers --run-dir "$run" --device "$CLUSTER_DEVICE"
  "$PY" -m depthlab weights --run-dir "$run" --device "$CLUSTER_DEVICE"
  "$PY" -m depthlab speculate --run-dir "$run" --scan --device "$CLUSTER_DEVICE"
  "$PY" -m depthlab speculate --run-dir "$run" --rescale --scan --device "$CLUSTER_DEVICE"
  "$PY" -m depthlab speculate --run-dir "$run" --temperature 0 --device "$CLUSTER_DEVICE"
done
