#!/bin/bash
# Run ON YOUR LAPTOP: copy a Jean-Zay campaign's small outputs back (no checkpoints): per-run metrics.jsonl,
# status.json, config.json, param_report.*; results/throughput/jeanzay/; the job logs. One SSH connection for all.
#   bash cluster/jeanzay/fetch.sh                                  # runs/hp_transfer/xfer100m_w512_jz
#   bash cluster/jeanzay/fetch.sh runs/seed_transfer/<stage> ...   # any other run trees
# then e.g. .venv/bin/python cluster/hp_transfer.py --cluster jeanzay --figure
# Configs are generated on Jean-Zay (they depend on JZ_GPU): configs/hp_transfer/xfer100m_w512_jz is fetched too,
# never overwriting local files.
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/jeanzay/config.sh
jz_require JZ_USER
export JZ_SSH_OPTS="-o ControlMaster=auto -o ControlPath=/tmp/jz-%C -o ControlPersist=120"
SRC="${JZ_USER}@${JZ_HOST}:$(jz_remote_dir)"
RSH="ssh $JZ_SSH_OPTS"
TREES=("$@")
[ "${#TREES[@]}" -gt 0 ] || TREES=(runs/hp_transfer/xfer100m_w512_jz)
for t in "${TREES[@]}"; do
  mkdir -p "$t"
  # trailing /. : rsync follows the runs/ symlink on the remote side
  rsync -a -e "$RSH" --prune-empty-dirs --include='*/' --include='metrics.jsonl' --include='status.json' \
    --include='config.json' --include='param_report.*' --exclude='*' "$SRC/$t/." "$t/"
  echo "fetched $t: $(find "$t" -name status.json | wc -l | tr -d ' ') runs"
done
mkdir -p results/throughput/jeanzay configs/hp_transfer/xfer100m_w512_jz logs/cluster/jeanzay
rsync -a -e "$RSH" "$SRC/results/throughput/jeanzay/" results/throughput/jeanzay/ 2>/dev/null || true
rsync -a -e "$RSH" --ignore-existing "$SRC/configs/hp_transfer/xfer100m_w512_jz/" configs/hp_transfer/xfer100m_w512_jz/ \
  2>/dev/null || echo "(no Jean-Zay LR-transfer configs yet)"
rsync -a -e "$RSH" --include='xfer_*' --include='jz_*' --exclude='*' "$SRC/logs/cluster/" logs/cluster/jeanzay/
# shellcheck disable=SC2086
ssh $JZ_SSH_OPTS -O exit "${JZ_USER}@${JZ_HOST}" 2>/dev/null || true
echo "done"
