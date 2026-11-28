# Jean-Zay cheatsheet

Every command runs **from the laptop, in the project folder**, unless marked *(login node)*. The scripts are in `cluster/jeanzay/`; the settings are in `cluster/jeanzay/config.sh`.

## Your setup (already done)

| item | value |
|---|---|
| login | `ujc36dv@jean-zay.idris.fr` (only from an IP registered with IDRIS) |
| project / Slurm account | `bjl` → `--account=bjl@a100` (not `AD011018455`, which is the eDARI file number) |
| allocation | 2000 A100 GPU-hours, 9 Oct 2026 – 9 Oct 2027 |
| QoS | `qos_gpu_a100-t3` (production, ≤ 20 h per job), `qos_gpu_a100-dev` (tests, ≤ 2 h) |
| node | 8 × A100 per node, 8 CPUs per GPU (`--cpus-per-task=8 --hint=nomultithread`; more CPUs are billed as extra GPUs) |
| software | `module load arch/a100 pytorch-gpu/py3/2.8.0`, then `.venv` (with `--system-site-packages`) |
| storage | code, configs, logs, `.venv` in `$WORK/Hyperparameter_transfer` (5 TB, project-wide); `data/` and `runs/` are links to `$SCRATCH/Hyperparameter_transfer` (large, **not backed up, purged when unused** → fetch results) |
| internet | login nodes: yes; **compute nodes: no** (W&B offline, uploaded from the login node) |

## 1. Open the connection (once per working session)

```bash
bash cluster/jeanzay/jz.sh open      # type the password once; reused by every command for 8 h of idleness
bash cluster/jeanzay/jz.sh close     # end it
```
Claude Code on the laptop uses the same connection once it is open.

## 2. Send code, then run anything

```bash
bash cluster/jeanzay/jz.sh sync                      # copy the code (depthlab, cluster, configs, tests, docs) to $WORK
bash cluster/jeanzay/jz.sh run '<command>'           # run in $WORK/Hyperparameter_transfer, modules + .venv loaded
bash cluster/jeanzay/jz.sh sh  '<command>'           # same without modules (squeue, ls, du, ...)
bash cluster/jeanzay/jz.sh shell                     # interactive login shell in the project folder
```

### Run your own bash or sbatch file
1. Write it locally, inside the repo (e.g. `cluster/jeanzay/my_job.sbatch`).
2. `bash cluster/jeanzay/jz.sh sync`.
3. Submit it **with the account, constraint and QoS** (every Jean-Zay job needs all three):
```bash
bash cluster/jeanzay/jz.sh sh 'sbatch --account=bjl@a100 -C a100 --qos=qos_gpu_a100-t3 \
     --gres=gpu:1 --cpus-per-task=8 --hint=nomultithread --time=02:00:00 \
     --output=logs/cluster/%x.%j.out cluster/jeanzay/my_job.sbatch'
```
Inside the script, start with the job environment:
```bash
source cluster/jeanzay/config.sh && jz_modules     # modules, offline W&B and Hugging Face
.venv/bin/python ...
```
A plain bash script that only needs the login node (no GPU): `bash cluster/jeanzay/jz.sh run 'bash cluster/jeanzay/my_script.sh'`.

### An array over a runs file (one GPU per line)
```bash
bash cluster/jeanzay/jz.sh run 'bash cluster/jeanzay/submit_array.sh <runs.tsv> <name> <time> [parallel] [after-job]'
DRY_RUN=1 ...                                        # prints the sbatch command only
```
`<runs.tsv>` has lines `config<TAB>run_dir`. A finished run is skipped and a checkpointed one resumes, so resubmitting continues an array.

### The campaign stages (generator `cluster/seed_xfer.py`)
```bash
bash cluster/jeanzay/jz.sh run 'python cluster/seed_xfer.py --stage phase1'                    # dry run: runs, A100-hours
bash cluster/jeanzay/jz.sh run 'python cluster/seed_xfer.py --stage phase1 --pilot --submit'   # one run per shape
bash cluster/jeanzay/jz.sh run 'python cluster/seed_xfer.py --stage phase1 --submit'           # the arrays
```
Phase 1 is `sx_w0` (width check), `sx_epsqk` (Adam ε × QK-norm, with the baseline) and `sx_wd` (weight decay). Phase 2 is the seed stages, `sx_depth`, `sx_ladder` and `sx_depth_rep`. Set `JZ_TFLOPS=<measured>` in front of the command for correct cost estimates.

## 3. Watch

```bash
bash cluster/jeanzay/jz.sh status            # squeue --me + jobs of the last 24 h
bash cluster/jeanzay/jz.sh log <job|name>    # end of the newest matching log      (follow = live; Ctrl-C stops watching only)
bash cluster/jeanzay/jz.sh hours             # GPU-hours used on the allocation (idracct)
bash cluster/jeanzay/jz.sh cancel <job id>   # scancel
```
Storage: `bash cluster/jeanzay/jz.sh sh 'idr_quota_user; du -sh $SCRATCH/Hyperparameter_transfer/*'` (quota numbers refresh once a day).

## 4. W&B

```bash
bash cluster/jeanzay/jz.sh wandb-login       # once; paste the API key (needs wandb >= 0.31 in .venv for the long keys)
bash cluster/jeanzay/jz.sh wandb             # upload the offline runs now
bash cluster/jeanzay/jz.sh wandb-watch       # upload every 15 min while the terminal is open
```
Server: `api.forge.coreweave.com`, the same as Ceremade. Project: `depthlab-seed-xfer`.
- Main curves: `val_loss`, `grad_norm`.
- Attention: `attn_logit_max`, `attn_entropy`, `attn_sink`.
- Output logits: `out_logsumexp`.
- Per module: `mon/<module>/{upd_ratio,disp_init,grad_norm,w_rms}`.

## 5. Results back to the laptop

```bash
bash cluster/jeanzay/jz.sh fetch seed_xfer                       # metrics, status, configs, logs (no checkpoints)
.venv/bin/python cluster/seed_xfer_analysis.py --stage phase1 --plot
```

## First time only (already done; for a new machine or account)
1. Fill `cluster/jeanzay/config.sh`: `JZ_USER`, `JZ_ACCOUNT`, `JZ_QOS`, `JZ_QOS_DEV`, `JZ_MODULES`. `bash cluster/jeanzay/preflight.sh` *(login node)* lists the valid values.
2. `jz.sh sync`.
3. `bash cluster/jeanzay/setup_env.sh` *(login node)*: builds `.venv` and the `$SCRATCH` links.
4. `bash cluster/jeanzay/stage_data.sh`: run on the laptop with the Ceremade VPN. It streams the corpus and checks SHA-256.
5. `jz.sh smoke`: GPU test on the dev queue. It prints `export JZ_TFLOPS=...`.

## When something goes wrong

| symptom | cause and fix |
|---|---|
| `Permission denied` at login | wrong password (typo); after repeated failures IDRIS may lock the account |
| `could not read $WORK` | `$WORK` is only set in login shells: fixed in `config.sh` (`bash -lc`) |
| `Invalid cross-device link` (tar) | extracting through the `data/` link: `stage_data.sh` now extracts into the resolved `$SCRATCH` path |
| a `jz.sh` command hangs | stale shared connection: `jz.sh close`; if that hangs, `pkill -f 'ControlPath=/tmp/jz'; rm -f /tmp/jz-*`, then `jz.sh open` |
| `API key must be 40 characters` | old `wandb` from the module: `jz.sh run '.venv/bin/python -m pip install --upgrade "wandb==0.31.0"'` |
| sbatch rejected (account/QoS) | use `bjl@a100`, `-C a100` and one of the two QoS above |
| job billed for more GPUs than expected | `--cpus-per-task` above 8 per GPU |
| results missing after weeks | `$SCRATCH` purge: fetch to the laptop when a stage ends |
| every run ~0.5 s/step whatever its size | data read from Lustre, not the GPU: `array.sbatch` must export `DEPTHLAB_DATA_IN_RAM=1` (fixed 26 Nov) |
| `holds a different design` on `--submit` | the code changed since the configs were written: compare with the manifest before deleting anything (a `pilot_<stage>.tsv` is accepted) |
