#!/bin/bash
# Submit a multi-day depthlab run as a chain of dependent jobs. Each job checkpoints on SIGUSR1
# (sent 5 min before its time limit) and the next one resumes from the latest checkpoint.
#   bash cluster/submit_chain.sh configs/fineweb_2b_completep.json runs/fineweb_2b_completep 4
# Cancel the whole chain with: scancel <all job ids printed>.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$#" -eq 3 ] || { echo "usage: $0 CONFIG RUN_DIR N_JOBS" >&2; exit 2; }
config="$1"; run_dir="$2"; n_jobs="$3"
case "$n_jobs" in ''|*[!0-9]*|0) echo "N_JOBS must be a positive integer" >&2; exit 2 ;; esac

job_id() { sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p'; }

prev=$(bash cluster/submit_depth.sh "$config" "$run_dir" | tee /dev/stderr | job_id)
for _ in $(seq 2 "$n_jobs"); do
  prev=$(CLUSTER_DEPENDENCY="$prev" bash cluster/submit_depth.sh --resume "$run_dir" | tee /dev/stderr | job_id)
done
