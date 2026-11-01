#!/bin/bash
# Run on the cluster from the project root:
#   bash cluster/download_dataset.sh URL data/my_corpus [val_every] [tokenizer] [vocab_size] [min_frequency]
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh

URL="${1:-}"
OUT_DIR="${2:-}"
VAL_EVERY="${3:-50}"
TOKENIZER="${4:-bytes}"
VOCAB_SIZE="${5:-8192}"
MIN_FREQUENCY="${6:-2}"
if [ -z "$URL" ] || [ -z "$OUT_DIR" ]; then
  echo "usage: $0 URL OUTPUT_DIR [VAL_EVERY] [TOKENIZER] [VOCAB_SIZE] [MIN_FREQUENCY]" >&2
  exit 2
fi
case "$OUT_DIR" in
  /*|../*|*/../*|*/..)
    echo "OUTPUT_DIR must be inside the project directory" >&2
    exit 2
    ;;
esac
case "$VAL_EVERY" in
  ''|*[!0-9]*|0)
    echo "VAL_EVERY must be a positive integer" >&2
    exit 2
    ;;
esac
case "$TOKENIZER" in
  bytes|bpe) ;;
  *) echo "TOKENIZER must be bytes or bpe" >&2; exit 2 ;;
esac

RAW_DIR="$OUT_DIR/.raw"
RAW_FILE="$RAW_DIR/corpus.txt"
MANIFEST="$OUT_DIR/manifest.json"
PY="$PWD/.venv/bin/python"
test -x "$PY" || { echo "missing cluster environment: run cluster/setup_env.sh" >&2; exit 1; }

mkdir -p "$RAW_DIR"
if [ -e "$RAW_FILE" ]; then
  echo "using existing download: $RAW_FILE"
else
  echo "downloading dataset from $URL"
  curl --fail --location --retry 3 --output "$RAW_FILE.tmp" "$URL"
  mv "$RAW_FILE.tmp" "$RAW_FILE"
fi

if [ -e "$MANIFEST" ]; then
  echo "dataset already prepared: $MANIFEST"
else
  "$PY" -m depthlab prepare \
    --source "$RAW_FILE" \
    --out "$OUT_DIR" \
    --val-every "$VAL_EVERY" \
    --tokenizer "$TOKENIZER" \
    --vocab-size "$VOCAB_SIZE" \
    --min-frequency "$MIN_FREQUENCY"
fi

echo "dataset ready: $OUT_DIR/manifest.json"
