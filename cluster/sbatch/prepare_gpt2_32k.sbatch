#!/bin/bash
#SBATCH --job-name=prepare_gpt2_32k
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH -c 8
#SBATCH --time=0-08:00:00
#SBATCH --exclude=clust1,clust2,clust12
#SBATCH --output=logs/cluster/%x.%j.out
#SBATCH --error=logs/cluster/%x.%j.out

# Tokenize the FineWeb 2B corpus (data/fineweb_2b/.raw/corpus.txt, 8.0 GB, the text behind Stage A's shards) with
# GPT-2's BPE cut to 32,768 ids (depthlab/data.py, gpt2_truncated_tokenizer; files in assets/tokenizers/gpt2), into
# data/fineweb_2b_gpt2_32k: same documents, same order, same train/val split (doc_id % 50 == 0 -> val) as fineweb_2b.
# uint16 shards. CPU only (no GPU taken).
#   sbatch cluster/sbatch/prepare_gpt2_32k.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1
PY="$PWD/.venv/bin/python"
OUT=data/fineweb_2b_gpt2_32k
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
test -f data/fineweb_2b/.raw/corpus.txt || { echo "missing data/fineweb_2b/.raw/corpus.txt" >&2; exit 1; }
test ! -e "$OUT/manifest.json" || { echo "$OUT/manifest.json exists: refusing to overwrite" >&2; exit 1; }
"$PY" -m depthlab prepare --source data/fineweb_2b/.raw/corpus.txt --out "$OUT" --val-every 50 \
  --tokenizer gpt2 --vocab-size 32768 --gpt2-dir assets/tokenizers/gpt2
"$PY" - <<'EOF'
import json, numpy as np
m = json.load(open("data/fineweb_2b_gpt2_32k/manifest.json"))
old = json.load(open("data/fineweb_2b/manifest.json"))
for split in ("train", "val"):
    a = np.memmap(f"data/fineweb_2b_gpt2_32k/{m['splits'][split]['file']}", dtype=m["dtype"], mode="r")
    print(split, f"{m['splits'][split]['tokens']:,} tokens, {m['splits'][split]['documents']:,} docs "
          f"(fineweb_2b: {old['splits'][split]['documents']:,} docs), max id {int(a.max())}, eos {m['tokenizer']['eos_id']}")
    assert m["splits"][split]["documents"] == old["splits"][split]["documents"]
    assert int(a.max()) < m["tokenizer"]["vocab_size"]
print("bytes per token:", round(m["source"]["bytes"] / sum(s["tokens"] for s in m["splits"].values()), 3))
EOF
echo "finished at $(date)"
