# Submitting a depthlab job to CEREMADE

This guide describes the complete workflow for sending a training job to the CEREMADE
SLURM cluster.

## 1. Configure the cluster connection

On your laptop, edit [`config.sh`](./config.sh) or export these variables:

```bash
export CLUSTER_USER="your_login"
export CLUSTER_HOST="cluster3.ceremade.dauphine.lan"
export REMOTE_DIR="Run_Ceremade"
export MAIL_USER="your_email@example.com"
```

The default values are defined in [`config.sh`](./config.sh).

The laptop needs access to the CEREMADE network or the Dauphine VPN.

### If SSH times out

An error such as:

```text
ssh: connect to host cluster.ceremade.dauphine.lan port 22: Operation timed out
```

means that the connection did not reach the SSH service. It is not caused by the Python
environment, the virtual environment, or the project files.

Check these items in order:

1. Connect the laptop to the Dauphine VPN or CEREMADE network.
2. Confirm the cluster hostname provided by CEREMADE. The shared configuration currently uses:

   ```bash
   cluster3.ceremade.dauphine.lan
   ```

   If CEREMADE instead gives you the cluster alias, set it explicitly:

   ```bash
   export CLUSTER_HOST="cluster.ceremade.dauphine.lan"
   ```

   You can also edit `CLUSTER_HOST` in [`config.sh`](./config.sh).
3. Test DNS resolution:

   ```bash
   ping -c 1 "$CLUSTER_HOST"
   ```

4. Test TCP port 22:

   ```bash
   nc -vz "$CLUSTER_HOST" 22
   ```

5. Test SSH directly:

   ```bash
   ssh -o ConnectTimeout=10 "$CLUSTER_USER@$CLUSTER_HOST"
   ```

6. Retry synchronization:

   ```bash
   bash cluster/sync_to_cluster.sh
   ```

If `ping`, `nc`, and `ssh` all time out, stop retrying the synchronization script: the issue is
the VPN, network route, firewall, or hostname. If DNS fails, the hostname is not available from
the current network. If port 22 is reachable but SSH reports authentication errors, then the
network is working and the issue is your login, SSH key, or cluster account.

## 2. Synchronize the code

From the project root on your laptop:

```bash
bash cluster/sync_to_cluster.sh
```

By default this transfers the code, configuration files, tests, and cluster scripts, but not
the local `data/` directory. This is intentional: large datasets should normally be downloaded
directly on the cluster.

To copy an already prepared local dataset instead:

```bash
bash cluster/sync_to_cluster.sh --with-data
```

## 3. Log in and create the environment

```bash
ssh koubbi@cluster3.ceremade.dauphine.lan
cd Run_Ceremade
bash cluster/setup_env.sh
```

The setup script creates `.venv`, installs PyTorch, installs the BPE tokenizer dependency, and
installs this project in editable mode.

The cluster CPUs may not support the x86-64-v2 instructions used by NumPy 2.4 and newer. The
project therefore pins NumPy below 2.4. If the environment was created before this pin was
added and importing NumPy fails with an `X86_V2` error, repair it on the cluster with:

```bash
uv pip install --python .venv/bin/python --force-reinstall "numpy<2.4"
```

Then verify the import:

```bash
.venv/bin/python -c "import numpy; print(numpy.__version__)"
```

If the import succeeds, continue with the dataset preparation command.

Run this again after changing dependencies or when the cluster environment needs updating.

## 4. Prepare a dataset on the cluster

The input corpus must be a UTF-8 text file with documents separated by:

```text
<|endoftext|>
```

For a byte-tokenized dataset:

```bash
bash cluster/download_dataset.sh \
  https://example.org/corpus.txt \
  data/my_corpus \
  50 \
  bytes
```

For a BPE-tokenized dataset:

```bash
bash cluster/download_dataset.sh \
  https://example.org/corpus.txt \
  data/my_corpus_bpe \
  50 \
  bpe \
  8192 \
  2
```

The positional arguments are:

```text
URL OUTPUT_DIR VAL_EVERY TOKENIZER VOCAB_SIZE MIN_FREQUENCY
```

The command creates:

```text
data/my_corpus_bpe/
├── .raw/corpus.txt
├── tokenizer.json       # BPE only
├── train.bin
├── val.bin
└── manifest.json
```

For BPE, inspect the generated vocabulary:

```bash
python -m json.tool data/my_corpus_bpe/manifest.json | less
```

Copy `tokenizer.vocab_size` from the manifest into `model.vocab_size` in the training config.
For the byte tokenizer, use `model.vocab_size: 257`.

## 4a. Use FineWeb

FineWeb is downloaded directly on the cluster through Hugging Face streaming. The downloader
does not materialize the complete dataset: it stops after `MAX_DOCS` non-empty documents.
This is important because FineWeb is much larger than the local TinyStories example.

First synchronize the code and install the environment:

```bash
bash cluster/sync_to_cluster.sh
ssh koubbi@cluster3.ceremade.dauphine.lan
cd Run_Ceremade
bash cluster/setup_env.sh
```

Download 100,000 documents from the `sample-10BT` FineWeb configuration and train a 32,768-token
BPE tokenizer:

```bash
bash cluster/download_fineweb.sh \
  sample-10BT \
  train \
  100000 \
  data/fineweb_100k \
  32768
```


#custom
```bash
bash cluster/download_fineweb.sh \
  sample-10BT \
  train \
  100000 \
  data/fineweb_100k \
  4096
```
The arguments are:

```text
FINEWEB_CONFIG SPLIT MAX_DOCS OUTPUT_DIR BPE_VOCAB_SIZE
```

The default values are:

```text
config:       sample-10BT
split:        train
max_docs:     100000
output:       data/fineweb_sample-10BT_100000
vocab_size:   32768
```

The script uses:

```python
load_dataset(
    "HuggingFaceFW/fineweb",
    name="sample-10BT",
    split="train",
    streaming=True,
)
```

It reads the `text` field, inserts `<|endoftext|>` between documents, trains BPE only on the
training documents selected by `val_every`, and writes:

```text
data/fineweb_100k/
├── .raw/corpus.txt
├── tokenizer.json
├── train.bin
├── val.bin
└── manifest.json
```

The raw corpus is intentionally retained so the preparation can be inspected or repeated.
The generated manifest records the source split, tokenizer, vocabulary, shard sizes, and hashes.

After preparation, read the actual vocabulary:

```bash
grep -A 10 '"tokenizer"' data/fineweb_100k/manifest.json
```

Set that value in the model configuration. For example, if the manifest reports `32768`:

```json
{
  "model": {
    "vocab_size": 32768,
    "d_model": 512,
    "depth": 16,
    "head_dim": 64,
    "ffn_dim": 1408,
    "context_length": 2048
  },
  "data": {
    "manifest": "data/fineweb_100k/manifest.json"
  }
}
```

FineWeb configurations and sizes can change. If a configuration is unavailable, check the
dataset page or use another available FineWeb configuration. The downloader fails explicitly
if Hugging Face cannot resolve the requested configuration or if no documents are returned.

For a quick smoke test, use a small subset:

```bash
bash cluster/download_fineweb.sh sample-10BT train 1000 data/fineweb_1k 4096
```

Do not use a 1,000-document dataset for final training; it is only for testing the pipeline.

## 5. Check the configuration

The project includes example configurations:

- [`smoke_cpu.json`](../configs/smoke_cpu.json) — small CPU-oriented example.
- [`muon_cpu.json`](../configs/muon_cpu.json) — Muon hidden-matrix optimizer example.

Use `model.d_model` for the hidden dimension:

```json
"model": {
  "vocab_size": 8192,
  "context_length": 128,
  "d_model": 512,
  "depth": 16,
  "head_dim": 64,
  "ffn_dim": 1408
}
```

The `vocab_size` must match the dataset manifest. `d_model` must be divisible by `head_dim`.

Before submitting, print the resolved parameterization:

```bash
.venv/bin/python -m depthlab report \
  --config configs/my_config.json
```

## 6. Create the FineWeb training config

Do not submit [`muon_cpu.json`](../configs/muon_cpu.json) unchanged for FineWeb: it is an
example and initially points at the TinyStories manifest. After FineWeb preparation, create a
FineWeb-specific config by copying it and updating the manifest and vocabulary:

```bash
cp configs/muon_cpu.json configs/fineweb_muon.json
FINEWEB_MANIFEST=data/fineweb_100k/manifest.json
VOCAB_SIZE=$(
  .venv/bin/python - "$FINEWEB_MANIFEST" <<'PY'
import json
import sys
print(json.load(open(sys.argv[1]))["tokenizer"]["vocab_size"])
PY
)
.venv/bin/python - "$FINEWEB_MANIFEST" "$VOCAB_SIZE" <<'PY'
import json
import sys
from pathlib import Path

path = Path("configs/fineweb_muon.json")
config = json.loads(path.read_text())
config["model"]["vocab_size"] = int(sys.argv[2])
config["data"]["manifest"] = sys.argv[1]
config["train"]["device"] = "cuda"
config["logging"]["wandb"] = True
config["logging"]["mode"] = "online"
path.write_text(json.dumps(config, indent=2) + "\n")
print(f"wrote {path} with vocab_size={sys.argv[2]}")
PY
```

Set `logging.entity` to your W&B entity if needed. If you do not use an entity, leave it `null`.
Authenticate before using online logging:

```bash
.venv/bin/wandb login
```

Inspect the final resolved configuration before submitting:

```bash
.venv/bin/python -m depthlab report \
  --config configs/fineweb_muon.json
```

## 7. Submit a GPU job

From the project root on the cluster:

```bash
bash cluster/submit_depth.sh \
  configs/fineweb_muon.json \
  runs/fineweb_muon
```

The default submission requests:

- partition: `gpu`;
- one GPU;
- four CPUs;
- two days of wall time;
- CUDA execution.

### Optional Weights & Biases logging

Install the environment, then authenticate once on the cluster:

```bash
.venv/bin/wandb login
```

Enable logging in the JSON config:

```json
"logging": {
  "wandb": true,
  "project": "depthlab",
  "entity": "your_entity",
  "name": "fineweb-muon-512x16",
  "mode": "online",
  "save_checkpoints": false
}
```

W&B receives training/validation metrics, the resolved config, dataset hash, and parameter
report. Checkpoint uploads are disabled by default; set `save_checkpoints` to `true` only if
you want full checkpoint artifacts uploaded. The W&B run ID is the same as the local run ID,
so `--resume` continues the existing run.

Override those settings for a particular submission:

```bash
CLUSTER_PARTITION=gpu \
CLUSTER_GRES=gpu:1 \
CLUSTER_CPUS=8 \
CLUSTER_TIME=2-00:00:00 \
CLUSTER_DEVICE=cuda \
  bash cluster/submit_depth.sh configs/my_config.json runs/my_gpu_run
```

## 8. Submit a CPU job

```bash
CLUSTER_PARTITION=debug \
CLUSTER_GRES= \
CLUSTER_CPUS=64 \
CLUSTER_TIME=7-00:00:00 \
CLUSTER_DEVICE=cpu \
  bash cluster/submit_depth.sh configs/my_config.json runs/my_cpu_run
```

The submission script omits `--gres` when `CLUSTER_GRES` is empty.
The example requests 64 CPU cores for up to 7 days. The partition may impose lower limits or
have fewer available cores; check `sinfo -o "%P %c %a %l %D"` first and reduce these values if
SLURM rejects the request.

## 9. Monitor the job

Show your jobs in the queue:

```bash
squeue -u "$USER"
```

Show the project-specific status:

```bash
bash cluster/status.sh
```

Inspect the output log:

```bash
ls -t logs/cluster/
tail -f logs/cluster/depthlab_my_gpu_run.*.out
```

The run directory contains metrics and checkpoints:

```text
runs/my_gpu_run/
├── config.json
├── metrics.jsonl
├── status.json
├── latest.json
└── checkpoints/
```

## 10. Resume an interrupted or timed-out job

The training loop checkpoints at optimizer-step boundaries. Submit a new job using the saved
run directory:

```bash
bash cluster/submit_depth.sh --resume runs/my_gpu_run
```

Do not pass a new config when resuming. The saved configuration and dataset manifest are checked
against the checkpoint to prevent accidentally changing the experiment.

## 11. Evaluate or inspect a completed run

Validation loss:

```bash
.venv/bin/python -m depthlab evaluate \
  --run-dir runs/my_gpu_run
```

Parameter and activation drift report:

```bash
.venv/bin/python -m depthlab probe \
  --run-dir runs/my_gpu_run
```

## 12. Copy results back to the laptop

Run this on the laptop:

```bash
source cluster/config.sh
rsync -av \
  "$CLUSTER_USER@$CLUSTER_HOST:$REMOTE_DIR/runs/my_gpu_run/" \
  "runs/my_gpu_run/"
```

To copy logs:

```bash
mkdir -p logs/cluster
rsync -av \
  "$CLUSTER_USER@$CLUSTER_HOST:$REMOTE_DIR/logs/cluster/" \
  logs/cluster/
```

## Common errors

### `config not found`

Submit from the project root and use a repository-relative config path:

```bash
cd Run_Ceremade
bash cluster/submit_depth.sh configs/my_config.json runs/my_run
```

### `tokenizer vocab exceeds model vocab`

Set `model.vocab_size` to the `vocab_size` recorded in the dataset manifest.

### `CUDA out of memory`

Reduce one or more of:

- `data.microbatch_sequences`;
- `model.context_length`;
- `model.d_model`;
- `model.ffn_dim`.

Use `accumulation_steps` to preserve the effective batch size after reducing the microbatch.

### Job remains pending

Inspect the reason:

```bash
squeue -j JOB_ID -o "%.18i %.9T %.30R"
```

The requested partition, GPU type, or wall time may not currently be available.
