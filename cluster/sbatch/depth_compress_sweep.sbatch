#!/bin/bash
# Depth-compression sweeps on one run, at the pilot's budget (1M calibration tokens unless stated, 196 validation and
# 256 test windows); submitted by cluster/submit_compress.sh with STAGE=early, expressive or combined.
# early:      where to compress, scalar gates. 12 of 16 blocks: [0, 8) compressed (first, last block of each pair)
#             against the suffix [8, 16); 8 of 16 blocks: [0, 12) in groups of 3 (first, last block), against the
#             pilot's every-other block.
# expressive: richer corrections on the pilot's plan (cut 0, pairs, first block), gates started from the pilot:
#             one factor per channel; low-rank updates of rank 8 and 32; full trainable copies. 4M tokens.
# combined:   low-rank (rank 8) and full copies on the two best early plans, gates started from each plan's scalar
#             fit of the early stage: [0, 8) keeping the last block of each pair (12 blocks) and [0, 12) in triples
#             keeping the first (8 blocks). 4M tokens.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source cluster/config.sh

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CLUSTER_CPUS}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

PY="$PWD/.venv/bin/python"
test -x "$PY" || { echo "missing cluster environment: run cluster/setup_env.sh" >&2; exit 1; }

RUN="${COMPRESS_RUN:?}"
EVAL=(--run-dir "$RUN" --device "$CLUSTER_DEVICE" --microbatch 8 --accumulation 1 --val-sequences 196
      --test-sequences 256 --latency)
# EXTRA (optional) is appended to every run and overrides earlier options, e.g. EXTRA="--max-steps 2" for a dry run.
# shellcheck disable=SC2086
run() { echo "== $(date +%T) $*"; "$PY" -m depthlab.compress "${EVAL[@]}" "$@" ${EXTRA:-}; }

"$PY" -m depthlab.compress --run-dir "$RUN" --device "$CLUSTER_DEVICE" --mode check

if [ "$STAGE" = "early" ]; then
  run --mode fit --calib-tokens 1000000 --eval-every 8 --stop 8                          # keeps 0,2,4,6, 8-15
  run --mode fit --calib-tokens 1000000 --eval-every 8 --stop 8 --pattern last           # keeps 1,3,5,7, 8-15
  run --mode fit --calib-tokens 1000000 --eval-every 8 --cutoff 8                        # keeps 0-7, 8,10,12,14
  run --mode fit --calib-tokens 1000000 --eval-every 8 --stop 12 --group-size 3          # keeps 0,3,6,9, 12-15
  run --mode fit --calib-tokens 1000000 --eval-every 8 --stop 12 --group-size 3 --pattern last  # 2,5,8,11, 12-15
elif [ "$STAGE" = "combined" ]; then
  for plan in "range0-8_g2_last:--stop 8 --pattern last" "range0-12_g3_first:--stop 12 --group-size 3"; do
    name="${plan%%:*}"; args="${plan#*:}"
    SCALAR="$RUN/compression/$name/fit/gates"
    test -f "$SCALAR/gates.pt" || { echo "no scalar fit at $SCALAR (run STAGE=early first)" >&2; exit 1; }
    for spec in "--correction lora --rank 8" "--correction full"; do
      # shellcheck disable=SC2086
      run --mode fit --calib-tokens 4000000 --eval-every 16 --init-gates "$SCALAR" $args $spec
    done
  done
else
  PILOT="${PILOT_GATES:-$RUN/compression/cut0_g2_first/pilot/gates}"
  test -f "$PILOT/gates.pt" || { echo "no pilot gates at $PILOT (set PILOT_GATES)" >&2; exit 1; }
  for spec in "--correction channel" "--correction lora --rank 8" "--correction lora --rank 32" \
              "--correction full"; do
    # shellcheck disable=SC2086
    run --mode fit --calib-tokens 4000000 --eval-every 16 --init-gates "$PILOT" $spec
  done
fi
echo "== $(date +%T) done"
