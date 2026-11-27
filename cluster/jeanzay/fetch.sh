#!/bin/bash
# Run ON YOUR LAPTOP: copy a Jean-Zay campaign's small outputs back (no checkpoints): per-run metrics.jsonl,
# status.json, config.json, param_report.*; results/throughput/jeanzay/; the job logs. One SSH connection for all.
#   bash cluster/jeanzay/fetch.sh                                  # runs/hp_transfer/xfer100m_w512_jz
#   bash cluster/jeanzay/fetch.sh runs/seed_transfer/<stage> ...   # any other run trees
#   bash cluster/jeanzay/fetch.sh seed_xfer                        # runs/seed_xfer/sx_* (cluster/seed_xfer.py)
# then e.g. .venv/bin/python cluster/hp_transfer.py --cluster jeanzay --figure
# Configs are generated on Jean-Zay (they depend on JZ_GPU): each tree's configs/<campaign>/<stage> is fetched too,
# never overwriting local files.
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/jeanzay/config.sh
jz_require JZ_USER
SRC="${JZ_USER}@${JZ_HOST}:$(jz_remote_dir)"
RSH="ssh $JZ_SSH_OPTS"
TREES=("$@")
[ "${#TREES[@]}" -gt 0 ] || TREES=(runs/hp_transfer/xfer100m_w512_jz)
if [ "${TREES[*]}" = seed_xfer ]; then
  TREES=()
  for t in $(jz_ssh "bash -lc 'cd \$WORK/$JZ_DIR && ls -d runs/seed_xfer/sx_* 2>/dev/null'" </dev/null | tr -d '\r'); do TREES+=("$t"); done
  [ "${#TREES[@]}" -gt 0 ] || { echo "no runs/seed_xfer/sx_* on Jean-Zay yet"; exit 0; }
fi
for t in "${TREES[@]}"; do
  mkdir -p "$t"
  # trailing /. : rsync follows the runs/ symlink on the remote side
  rsync -a -e "$RSH" --prune-empty-dirs --include='*/' --include='metrics.jsonl' --include='status.json' \
    --include='config.json' --include='param_report.*' --exclude='*' "$SRC/$t/." "$t/"
  echo "fetched $t: $(find "$t" -name status.json | wc -l | tr -d ' ') runs"
  c="configs/${t#runs/}"   # its generated configs, manifest and runs file
  mkdir -p "$c"
  rsync -a -e "$RSH" --ignore-existing "$SRC/$c/" "$c/" 2>/dev/null || echo "(no $c on Jean-Zay)"
done
mkdir -p results/throughput/jeanzay logs/cluster/jeanzay
rsync -a -e "$RSH" "$SRC/results/throughput/jeanzay/" results/throughput/jeanzay/ 2>/dev/null || true
rsync -a -e "$RSH" --include='xfer_*' --include='jz_*' --include='sx_*' --exclude='*' "$SRC/logs/cluster/" logs/cluster/jeanzay/
echo "done"
