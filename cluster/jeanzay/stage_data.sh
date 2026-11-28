#!/bin/bash
# Run ON YOUR LAPTOP (lab network or VPN for Ceremade, an IDRIS-registered IP for Jean-Zay). Streams a prepared corpus
# from the Ceremade cluster to Jean-Zay through the laptop (tar over two SSH connections, nothing written locally), then
# checks every file's SHA-256 on both sides. The two clusters cannot reach each other directly.
#   bash cluster/jeanzay/stage_data.sh                         # data/fineweb_2b_gpt2_32k (the LR-transfer corpus)
#   bash cluster/jeanzay/stage_data.sh data/fineweb_2b         # any other prepared corpus (its .raw/ is skipped)
# Lands in $WORK/$JZ_DIR/data, i.e. $SCRATCH (run cluster/jeanzay/setup_env.sh first so that data/ is the symlink).
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/config.sh            # Ceremade: CLUSTER_USER, CLUSTER_HOST, REMOTE_DIR
source cluster/jeanzay/config.sh
jz_require JZ_USER
CORPUS="${1:-data/fineweb_2b_gpt2_32k}"
CORPUS="${CORPUS%/}"
case "$CORPUS" in data/*/*|data) echo "give a corpus directly under data/, e.g. data/fineweb_2b" >&2; exit 1 ;; data/?*) ;; *) echo "the corpus must be under data/" >&2; exit 1 ;; esac
CM="${CLUSTER_USER}@${CLUSTER_HOST}"
JZ="${JZ_USER}@${JZ_HOST}"
CM_OPTS="-o ControlMaster=auto -o ControlPath=/tmp/cm-%C -o ControlPersist=300"
JZ_PROJECT=$(jz_remote_dir)

# shellcheck disable=SC2086
ssh $JZ_SSH_OPTS "$JZ" "test -L '$JZ_PROJECT/data'" \
  || { echo "$JZ_PROJECT/data is not the \$SCRATCH symlink: run cluster/jeanzay/setup_env.sh there first" >&2; exit 1; }
# shellcheck disable=SC2086
ssh $JZ_SSH_OPTS "$JZ" "test ! -e '$JZ_PROJECT/$CORPUS/manifest.json'" \
  || { echo "$CORPUS already on Jean-Zay; delete it there to copy it again" >&2; exit 1; }
# shellcheck disable=SC2086
echo "== $CORPUS on Ceremade: $(ssh $CM_OPTS "$CM" "du -sh --exclude=.raw '$REMOTE_DIR/$CORPUS' | cut -f1")"
# Extract into the resolved $SCRATCH directory, not through the data/ symlink: on Jean-Zay, creating a directory
# through the $WORK -> $SCRATCH symlink fails with "Invalid cross-device link".
NAME="${CORPUS#data/}"
# shellcheck disable=SC2086
ssh $CM_OPTS "$CM" "tar -C '$REMOTE_DIR/data' --exclude='.raw' -cf - '$NAME'" \
  | ssh $JZ_SSH_OPTS "$JZ" "D=\$(readlink -f '$JZ_PROJECT/data') && echo \"   into \$D\" >&2 && tar -C \"\$D\" -xf -"

echo "== checksums"
SUMS="cd '%s' && find '$CORPUS' -path '*/.raw' -prune -o -type f -print0 | sort -z | xargs -0 sha256sum"
# shellcheck disable=SC2059,SC2086
a=$(ssh $CM_OPTS "$CM" "$(printf "$SUMS" "$REMOTE_DIR")")
# shellcheck disable=SC2059,SC2086
b=$(ssh $JZ_SSH_OPTS "$JZ" "$(printf "$SUMS" "$JZ_PROJECT")")
# shellcheck disable=SC2086
ssh $CM_OPTS -O exit "$CM" 2>/dev/null || true
if [ "$a" = "$b" ]; then
  echo "identical: $(printf '%s\n' "$a" | wc -l | tr -d ' ') files"
else
  diff <(printf '%s\n' "$a") <(printf '%s\n' "$b") | head -20
  echo "MISMATCH: delete $CORPUS on Jean-Zay and copy again" >&2
  exit 1
fi
