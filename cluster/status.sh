#!/bin/bash
# Run ON THE CLUSTER from the project dir: queue state, last progress line of every job log,
# and failed commands.   bash cluster/status.sh
cd "$(dirname "$0")/.."
squeue -u "$USER" -o "%.10i %.22j %.8T %.10M %.12l %.10R"
echo
for f in $(ls -t logs/cluster/*.out 2>/dev/null); do
  printf "%-40s %s\n" "$(basename "$f")" "$(grep -E '^\[|^  \[|level|saved|job .* finished' "$f" | tail -1 | cut -c1-100)"
done
echo
grep -h "FAILED" logs/cluster/*.out 2>/dev/null && echo "(see the matching .out files for tracebacks)" || echo "no failed commands"
echo "results: $(ls results/raw/exp_5_*/*.npz 2>/dev/null | wc -l) files in results/raw"
