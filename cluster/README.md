# Running depthlab on the CEREMADE cluster

Jean-Zay (IDRIS): see [jeanzay/README.md](jeanzay/README.md), the same pipeline with account, QoS, modules and
offline W&B.

This checkout contains the standalone `depthlab` training package. The commands below submit
that package; the older experiment files in `cluster/jobs.yaml` are not used by this workflow.

## Submit a training job

On the laptop, configure the login in `cluster/config.sh`, then sync the code. Dataset transfer is
disabled by default:

```bash
bash cluster/sync_to_cluster.sh
ssh koubbi@cluster3.ceremade.dauphine.lan
cd Run_Ceremade
bash cluster/setup_env.sh
```

Download and prepare a dataset on the cluster:

```bash
bash cluster/download_dataset.sh \
  https://example.org/corpus.txt \
  data/my_corpus \
  50 \
  bpe \
  8192 \
  2
```

The source must use `<|endoftext|>` between documents. With `bpe`, the tokenizer is trained
on the training documents only. Then set the model vocabulary to the `vocab_size` in the
generated manifest and use this in the training config:

```json
"data": {
  "manifest": "data/my_corpus/manifest.json"
}
```

The generated manifest reports the actual tokenizer vocabulary. Copy that number into
`model.vocab_size`; a small corpus may produce fewer tokens than the requested vocabulary.

Submit the run:

```bash
bash cluster/submit_depth.sh configs/smoke_cpu.json runs/cluster_smoke
```

`submit_depth.sh` changes `train.device` to `cuda` by default. For a CPU node:

```bash
CLUSTER_PARTITION=debug CLUSTER_GRES='' CLUSTER_DEVICE=cpu \
  bash cluster/submit_depth.sh configs/smoke_cpu.json runs/cluster_cpu
```

Resume after a time limit or interruption:

```bash
bash cluster/submit_depth.sh --resume runs/cluster_smoke
```

If the dataset is already prepared locally and you explicitly want to copy it, use:

```bash
bash cluster/sync_to_cluster.sh --with-data
```

The run directory and checkpoints remain on the cluster. Retrieve them with `rsync` when needed.

---

The remaining sections below describe the legacy experiment workflow and are retained for reference.

The laptop finished Phase 1 (Qwen2.5-1.5B), the Llama-3.2 parent, and part of the retrofit model.
The 15 jobs in `cluster/jobs.yaml` run everything else (protocol Phase 2/3): the rest of the retrofit
pair, Huginn vs its recurrence-1 twin (+ block-level r=8 views, the r sweep, the step-10752
checkpoint), and Ouro-1.4B vs Qwen3-1.7B. Every experiment command uses `--skip_existing`, so
anything already in `results/raw` is not recomputed, and a failed job can simply be resubmitted.

**Hardware (checked 28 Oct 2026):** clust1–2 = Tesla T4 15 GB, clust3–8 and clust11–12 = Tesla P4
7.5 GB, clust9–10 = CPU only, driver 575.57.08. SLURM reports `MEMORY=1` per node, so the jobs do
not request memory.

**Where things run (updated 29 Oct 2026):** the retrofit and Ouro jobs ran on the P4 nodes (done). Huginn
(13.3 GiB in fp32) fills 91% of a T4 and ran at only 0.40 s per block there, while a whole 40-CPU node
(2x Xeon E5-2630 v4, 20 torch threads) does 0.24 s per block (the M4 laptop: 0.05 s). So the remaining
Huginn and Qwen3 work runs as 15 `cpu_*` jobs, each reserving a whole idle node (`-c 40`, partition
`debug`, `--device cpu`), longest first: ~60 node-hours, ~15 h with 4 idle nodes.

## 1. On your laptop

```bash
# once: set your CEREMADE login (and optionally MAIL_USER / REMOTE_HF_HOME) in cluster/config.sh
cluster/sync_to_cluster.sh              # code, configs and results/raw  (lab network or VPN)
cluster/sync_to_cluster.sh --hf-cache   # ONLY if the cluster cannot reach huggingface.co:
                                        # also copies the ~65 GB of weights and datasets
```

## 2. On the cluster (login node)

```bash
ssh koubbi@cluster3.ceremade.dauphine.lan
cd Depth_utility
bash cluster/setup_env.sh          # ~5 min: uv + Python 3.12 + torch 2.5.1 (CUDA build matching the
                                   # nodes' driver) + transformers 4.54.1. Re-runnable.
bash cluster/download_models.sh    # ~65 GB into $REMOTE_HF_HOME (skip if you used --hf-cache)
bash cluster/submit_all.sh         # submits the jobs not marked `done: true` (or the named ones)
```

The jobs run with `HF_HUB_OFFLINE=1`: compute nodes never need internet, but the weights must be
in the cache before you submit.

## 3. Monitor

```bash
bash cluster/status.sh             # queue, last progress line per job, failed commands
squeue -u $USER                    # or: ctop -t -s 1
tail -f logs/cluster/depth_huginn_r32_a.*.out
```
GPU usage: https://www.ceremade.dauphine.fr/affichage/cluster/cluster_gpu.html

Every job first runs the logit-equivalence test of its model on the GPU (explicit forward vs. the
original HF forward; results in `results/raw/equivalence/*_cuda.json`) and checks it landed on a
GPU with enough memory.

## 4. Get the results back (laptop)

```bash
cluster/fetch_results.sh           # rsync results/raw + logs, then rebuild figures and tables
```
Figures: `results/figs/`, statistics: `results/tables.md`. Then update `REPORT.md` (or ask Claude to).

## Troubleshooting

| Symptom | Fix |
|---|---|
| job exits with "wrong node class" (code 3) | the GPU it got has too little memory. Check the nodes with `sinfo -N -o "%N %G %m"` and fix the `exclude` lists in `cluster/jobs.yaml`, then `.venv/bin/python cluster/make_jobs.py` and resubmit. |
| job stays PENDING | the 16 GB nodes are busy; big jobs wait for clust1/clust2. Nothing to do, or submit fewer big jobs at a time. |
| `CUDA out of memory` in a Huginn job | Huginn uses 13.3 GiB of weights in fp32, leaving ~1.5 GiB. Lower `max_tokens` for `huginn` in `configs/experiments.yaml` (192 → 128), resync, resubmit the job. |
| `setup_env.sh`: driver too old | `TORCH_CUDA=cu118 bash cluster/setup_env.sh` (needs driver ≥ 450). |
| a command FAILED in the log | read the traceback in `logs/cluster/<job>.<id>.out`, fix, resync code, resubmit the same job: finished outputs are skipped. |
| time limit hit | resubmit the job (it resumes at the first missing output) or raise `time` in `jobs.yaml`. |

## Files

| File | Where it runs | Purpose |
|---|---|---|
| `config.sh` | both | login, host, paths, torch build |
| `sync_to_cluster.sh` | laptop | rsync code (+ optional HF cache) |
| `setup_env.sh` | cluster | Python environment |
| `download_models.sh` | cluster | weights + datasets at pinned revisions |
| `jobs.yaml` → `make_jobs.py` → `sbatch/*.sbatch`, `submit_all.sh` | – / cluster | SLURM jobs |
| `status.sh` | cluster | progress |
| `fetch_results.sh` | laptop | results back + figures + tables |
