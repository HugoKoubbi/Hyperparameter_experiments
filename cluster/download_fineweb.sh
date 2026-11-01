#!/bin/bash
# Download a bounded FineWeb subset on the cluster and prepare depthlab shards.
#
#   bash cluster/download_fineweb.sh [config] [split] [max_docs] [out_dir] [vocab_size]
# Example:
#   bash cluster/download_fineweb.sh sample-10BT train 100000 data/fineweb_100k 32768
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-sample-10BT}"
SPLIT="${2:-train}"
MAX_DOCS="${3:-100000}"
OUT_DIR="${4:-data/fineweb_${CONFIG}_${MAX_DOCS}}"
VOCAB_SIZE="${5:-32768}"
VAL_EVERY="${VAL_EVERY:-50}"
MIN_FREQUENCY="${MIN_FREQUENCY:-2}"
BPE_TRAIN_DOCS="${BPE_TRAIN_DOCS:-}"   # optional: train the BPE on the first N training documents only
PY="$PWD/.venv/bin/python"
RAW_DIR="$OUT_DIR/.raw"
RAW_FILE="$RAW_DIR/corpus.txt"
MANIFEST="$OUT_DIR/manifest.json"

case "$OUT_DIR" in
  /*|../*|*/../*|*/..)
    echo "OUT_DIR must be inside the project directory" >&2
    exit 2
    ;;
esac
case "$MAX_DOCS" in
  ''|*[!0-9]*|0) echo "MAX_DOCS must be a positive integer" >&2; exit 2 ;;
esac
case "$VOCAB_SIZE" in
  ''|*[!0-9]*|0) echo "VOCAB_SIZE must be a positive integer" >&2; exit 2 ;;
esac
test -x "$PY" || { echo "missing cluster environment: run cluster/setup_env.sh" >&2; exit 1; }

mkdir -p "$RAW_DIR"
PARTS_DIR="$RAW_DIR/parts"
STALL_MINUTES="${STALL_MINUTES:-20}"   # restart the download if nothing was written for this long
MAX_ATTEMPTS="${MAX_ATTEMPTS:-30}"
if [ ! -e "$RAW_FILE" ]; then
  mkdir -p "$PARTS_DIR"
  rm -f "$RAW_DIR/corpus.tmp"          # partial file of an older, non-resumable version
  attempt=0
  # The corpus is written as parts of 100000 documents; a restart skips the finished parts.
  while [ ! -e "$PARTS_DIR/DONE" ]; do
    attempt=$((attempt + 1))
    [ "$attempt" -le "$MAX_ATTEMPTS" ] || { echo "download failed after $MAX_ATTEMPTS attempts" >&2; exit 1; }
    echo "== download attempt $attempt ($(ls "$PARTS_DIR" | grep -c '^part_.*\.txt$') parts done)"
    touch "$PARTS_DIR/.alive"
    CONFIG="$CONFIG" SPLIT="$SPLIT" MAX_DOCS="$MAX_DOCS" PARTS_DIR="$PARTS_DIR" \
      "$PY" - <<'PY' &
import os
from pathlib import Path

from datasets import load_dataset

PART_DOCS = 100_000
config = os.environ["CONFIG"]
split = os.environ["SPLIT"]
max_docs = int(os.environ["MAX_DOCS"])
parts_dir = Path(os.environ["PARTS_DIR"])

for stale in parts_dir.glob("*.tmp"):
    stale.unlink()
done = sorted(parts_dir.glob("part_*.txt"))
count = PART_DOCS * len(done)
if count > 0:
    print(f"resuming after {count} documents ({len(done)} parts)", flush=True)

dataset = load_dataset("HuggingFaceFW/fineweb", name=config, split=split, streaming=True)
dataset = dataset.filter(lambda row: isinstance(row.get("text"), str) and bool(row["text"].strip()))
if count > 0:
    dataset = dataset.skip(count)

index = len(done)
output, in_part = None, 0
for row in dataset:
    if count >= max_docs:
        break
    if output is None:
        tmp = parts_dir / f"part_{index:05d}.tmp"
        output = tmp.open("w", encoding="utf-8")
    output.write(row["text"].strip().replace("\x00", " "))
    output.write("\n<|endoftext|>\n")
    count += 1
    in_part += 1
    if in_part == PART_DOCS or count >= max_docs:
        output.close()
        os.replace(tmp, parts_dir / f"part_{index:05d}.txt")
        index, in_part, output = index + 1, 0, None
        print(f"{count} documents", flush=True)
if output is not None:
    output.close()
    os.replace(tmp, parts_dir / f"part_{index:05d}.txt")
if count == 0:
    raise RuntimeError("FineWeb returned no non-empty text documents")
(parts_dir / "DONE").write_text(str(count))
print(f"downloaded {count} FineWeb documents", flush=True)
PY
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
      sleep 60
      if [ -z "$(find "$PARTS_DIR" -type f -mmin "-$STALL_MINUTES" | head -1)" ]; then
        echo "== no progress for $STALL_MINUTES minutes: restarting the download"
        kill "$pid" 2>/dev/null || true
        sleep 5
        kill -9 "$pid" 2>/dev/null || true
        break
      fi
    done
    wait "$pid" 2>/dev/null || true
  done
  cat "$PARTS_DIR"/part_*.txt > "$RAW_FILE.tmp"
  mv "$RAW_FILE.tmp" "$RAW_FILE"
  rm -rf "$PARTS_DIR"
  echo "wrote $(wc -c < "$RAW_FILE") bytes to $RAW_FILE"
else
  echo "using existing raw corpus: $RAW_FILE"
fi

# RAW_ONLY=1: stop after the raw corpus (for a machine that can reach Hugging Face; then rsync
# data/<out>/.raw/corpus.txt to the cluster and rerun this script there to tokenize).
[ "${RAW_ONLY:-0}" = "1" ] && { echo "raw corpus ready: $RAW_FILE"; exit 0; }

if [ ! -e "$MANIFEST" ]; then
  "$PY" -m depthlab prepare \
    --source "$RAW_FILE" \
    --out "$OUT_DIR" \
    --val-every "$VAL_EVERY" \
    --tokenizer bpe \
    --vocab-size "$VOCAB_SIZE" \
    --min-frequency "$MIN_FREQUENCY" \
    ${BPE_TRAIN_DOCS:+--bpe-train-docs "$BPE_TRAIN_DOCS"}
else
  echo "dataset already prepared: $MANIFEST"
fi

"$PY" - <<PY
import json
from pathlib import Path

manifest = json.loads(Path("$MANIFEST").read_text())
tokenizer = manifest["tokenizer"]
print(f"dataset ready: $MANIFEST")
print(f"documents: {sum(item['documents'] for item in manifest['splits'].values())}")
print(f"vocab_size: {tokenizer['vocab_size']}")
print("set model.vocab_size to this value before submitting")
PY
