#!/bin/bash
# Depth compression with learned residual factors on one run; submitted by cluster/submit_compress.sh.
# smoke: full-model invariance, teacher/naive/fixed on the test windows, an 8-step gate fit and a reload of its gates.
# pilot: the proposed budget of docs/depth_compression.md (1M calibration tokens, ~100k validation tokens).
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source cluster/config.sh

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CLUSTER_CPUS}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

PY="$PWD/.venv/bin/python"
test -x "$PY" || { echo "missing cluster environment: run cluster/setup_env.sh" >&2; exit 1; }

RUN="${COMPRESS_RUN:?}"
COMMON=(--run-dir "$RUN" --cutoff "${CUTOFF:?}" --pattern "${PATTERN:?}" --device "$CLUSTER_DEVICE")
OUT="$RUN/compression/cut${CUTOFF}_g2_${PATTERN}"
mkdir -p "$OUT"
echo "== $RUN, stage $STAGE, cutoff $CUTOFF, pattern $PATTERN -> $OUT"

"$PY" -m depthlab.compress "${COMMON[@]}" --mode check | tee "$OUT/check.log"
if [ "$STAGE" = "smoke" ]; then
  "$PY" -m depthlab.compress "${COMMON[@]}" --mode baseline --latency --out "$OUT/baseline"
  "$PY" -m depthlab.compress "${COMMON[@]}" --mode fit --calib-tokens 32768 --max-steps 8 --eval-every 2 \
    --microbatch 8 --out "$OUT/smoke_fit"
  "$PY" -m depthlab.compress "${COMMON[@]}" --mode evaluate --gates "$OUT/smoke_fit/gates" --out "$OUT/smoke_evaluate"
else
  # 4,096 tokens per Adam step: ~244 steps for 1M tokens (enough for delta to travel ~2 at lr 0.01).
  "$PY" -m depthlab.compress "${COMMON[@]}" --mode fit --calib-tokens 1000000 --microbatch 8 --accumulation 1 \
    --val-sequences 196 --test-sequences 256 --eval-every 8 --latency --out "$OUT/pilot_fit"
fi
