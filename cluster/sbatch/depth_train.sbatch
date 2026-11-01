#!/bin/bash
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source cluster/config.sh
mkdir -p "$(dirname "$DEPTH_RUN_DIR")"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CLUSTER_CPUS}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

PY="$PWD/.venv/bin/python"
test -x "$PY" || { echo "missing cluster environment: run cluster/setup_env.sh" >&2; exit 1; }

if [ "${DEPTH_RESUME:-0}" = "1" ]; then
  if grep -q '"status": "completed"' "$DEPTH_RUN_DIR/status.json" 2>/dev/null; then
    echo "run already completed: $DEPTH_RUN_DIR"; exit 0
  fi
  exec "$PY" -m depthlab train --run-dir "$DEPTH_RUN_DIR" --resume
fi

test -f "$DEPTH_CONFIG" || { echo "config not found: $DEPTH_CONFIG" >&2; exit 1; }
exec "$PY" -m depthlab train \
  --config "$DEPTH_CONFIG" \
  --run-dir "$DEPTH_RUN_DIR" \
  --set "train.device=${CLUSTER_DEVICE}"
