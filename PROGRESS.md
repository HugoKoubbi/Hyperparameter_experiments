# PROGRESS

Brief: `../CLAUDE_CODE_JEAN_ZAY.md`. Package: `depthlab/`. Spec: `docs/parameterization_spec.md`. Reuse and departures: `docs/reuse_and_departures.md`.

## Status labels
**Implemented** = the code exists. **CPU-tested** = it ran locally on macOS arm64 with Python 3.12.14, torch 2.8.0, CPU and fp32. Nothing is **GPU-tested** or **cluster-tested** yet.

## Done (2026-10-22): first vertical slice, CPU-tested
- Strict config with unknown-key errors, `--set` overrides, a resolved hash, and validation that rejects unsupported options (tying, biases, LayerNorm, world_size > 1).
- Model: RMSNorm, RoPE, SwiGLU, untied readout, SDPA and reference attention backends sharing one explicit scale. Packed `w_qkv` and `w_gate_up` expose q/k/v and gate/up to the probes.
- Presets `sp_paper`, `mup`, `depth_mup_adamw` (α = ½), `completep` (α = 1) and `alpha_family`, all computed in one function (`scaling_for`). Each tensor gets one role, and its init is applied once. `report` prints the per-tensor table.
- AdamW has one group per role with a fixed `lr_mult`, ε and weight decay, plus one scalar token schedule. Group settings are rechecked on resume.
- Data: `prepare` writes byte-level shards and a manifest (source sha256, document split rule, tokenizer identity, counts, checksums, packing policy). The training stream is a pure function of `(data_seed, cursor)`. The validation and probe sets are fixed.
- Checkpoints are published atomically. A full state holds model, optimizer, step, tokens, cursor, RNG, config and hash, parameterization report, manifest hash, code hash and environment. Each run also keeps a weight-only `init` snapshot. `latest.json` is updated last, older full states rotate out, `status.json` records running/stopped/completed/diverged/failed, and SIGTERM/SIGUSR1 trigger a checkpoint at the next step.
- `probe` writes the RMS and drift of every traced activation and parameter against the init snapshot.

### Results
- `pytest`: **28 passed**. Coverage: multipliers vs hand-written S1 Table 1 values at m_w = 2, m_L = 4 for all presets; base equivalence; role coverage; init statistics; schedule ratios; SDPA vs reference outputs and grads; causal invariance; logits identical in train/eval; bitwise resume; eval leaves training unchanged; accumulation matches the full batch; overfitting a tiny batch; a partial save is ignored; config drift is refused; the probe runs.
- Smoke run `configs/smoke_cpu.json`: completep, width 256, depth 4 (m_L = 2), 3.3M parameters, 160 steps × 2048 tokens, about 20 s total on CPU. Validation loss (nats/byte): 2.388 at step 40, 2.149 at 80, 1.995 at 120, 1.882 at 160. Stopping at step 80 and resuming gives **bitwise identical** weights and metric streams to an uninterrupted run (`runs/smoke` vs `runs/smoke_uninterrupted`).

## Done (2026-10-31): cluster-scale run preparation
- Muon orthogonalization fixed (normalization + quintic Newton-Schulz); it previously diverged for large updates. Note: Muon groups still ignore the preset's `lr_mult` (see docs/USER_GUIDE.md section 9).
- `prepare` streams the corpus (identical output on the test corpora) and accepts `--bpe-train-docs`.
- Configs `configs/fineweb_2b_{standard,completep}.json` (AdamW, 512x16, 2B tokens, W&B, 3 checkpoints kept).
- `cluster/submit_chain.sh` (chained resumable jobs), resumable FineWeb download with stall watchdog, `gpu` partition limited to 4 CPUs.
- `python -m depthlab budget`: parameters, FLOPs and optimal token counts (`depthlab/compute.py`).
- `docs/USER_GUIDE.md`: notice of use.

## Done (2026-11-02): looped depth and gated attention, CPU-tested
- `model.loop_count`: the `depth` blocks run `loop_count` times with shared weights; `m_L`, FLOPs and probe depths count applied blocks. Config `configs/fineweb_2b_looped_completep.json` (512 × 4 blocks × 4 loops).
- `model.attn_gate` (`headwise` | `tokenwise`) and `model.attn_gate_position` (`sdpa_output` | `dense_output`): sigmoid attention gate after Qiu et al. 2025 (S4). Gate weights get the `hidden_matrix` role (spec, issue 8). Works with looping. Config `configs/fineweb_2b_gated_completep.json` (headwise, SDPA output).
- Configs without the new keys keep their hash and parameterization report, so earlier runs still resume. Checked against the previous commit: identical init, logits, hash and report.
- `pytest`: **64 passed**. CPU smoke of the gated config (shrunk to 128 × 4): stop at step 20, resume, and probe all work.

## Done (2026-11-02, later): gate positions, attention sinks, LR sweep script, CPU-tested
- `attn_gate_position` also takes `query` / `key` / `value` (the gate scales that projection per head).
- Attention sinks: each eval logs `attn_sink` (+ per block) on the probe windows, prints it in the job log, and `probe` tabulates it. Non-gated forward unchanged (checked against the previous commit).
- `cluster/submit_lr_sweep.py`: one config + chain per (base config, LR); dry run by default. Tested locally with a stub `sbatch`, not yet on the cluster.
- `pytest`: **83 passed**.

## Done (2026-11-03): layer analyses and self-speculative decoding, CPU/MPS-tested
- `Transformer.forward(idx, layers=..., branch_scale=...)`: any sub-network of the applied stack (loops unrolled); the default forward is unchanged (bitwise, tested).
- `layers`: token norm before each norm and Figure 2 of Csordás et al. (2025), trained vs init, with the definitions of `Transformers_experiments/Norm_evolution`.
- `weights`: distance between the empirical laws of the units of every pair of blocks (MLP units (gate, up, down); heads W_qᵀW_k and W_o W_v; pre-norm gains folded in): unbiased energy coefficient and sliced W2 with a half-split floor, against the init (i.i.d. blocks) and each block's drift from its init; plus block-function similarity.
- `speculate`: self-speculative decoding, layer-skipping draft (`stride:S`, `first:K`, `skip:…`, list) verified by the full model; greedy reproduces greedy decoding and sampling is exact (Leviathan et al. 2023), both tested. Measured acceptance matches the teacher-forced 1 − TV(p, q). No KV cache: speedups are a cost model.
- `plot` (matplotlib, optional extra `plot`), `cluster/submit_analysis.sh`. User guide section 6.8.
- `pytest`: **95 passed**.

### Preliminary results (test bed, not the campaign)
TinyStories bytes, width 256, 16 applied layers (standard; CompleteP; CompleteP 4 blocks x 4 loops), 8.2M tokens on MPS.
Val loss 0.778 / 0.773 / 0.789 nats/byte. Runs `runs/local_*`, figures `runs/local_figures/` (git-ignored).
- Laws: MLP-unit law of block l vs l+1 at the noise level (energy coefficient 0.001, init 0.000), growing smoothly
  with the gap to 0.04 (standard) / 0.06 (CompleteP); each block drifts 0.016-0.021 from its init law. Same picture for
  both parameterizations, except block 0 of the standard run, whose law differs from block 1 (0.008 MLP, 0.09 OV).
  Heads (4 per layer) are noisy; CompleteP varies less across depth (largest gap QK 0.115 vs 0.154, OV 0.118 vs 0.211).
- Activations: standard multiplies the token norm by ~15 in block 0 (‖a+m‖/‖h‖ = 17), CompleteP grows smoothly
  (0.65 -> 5.5). All cosines positive (no "erasing" phase); the last block contributes more, as in Csordás et al.
- Speculative decoding (temperature 1, 4 drafts): layer-skipping drafts of the plain models accept 0.3-0.55 per token,
  so no speedup (cost model 0.5-0.8); CompleteP is no better than standard, and rescaling the branches does not help.
  The looped model's early exit after 2 of 4 loops accepts 0.86 (3 loops: 0.95): cost-model speedup 1.24 (greedy 1.36).
  Skipping block 0 alone costs TV 0.75 in standard vs 0.10 in CompleteP.
- Draft `stride:2@K` (first K layers dense, then every other one): at 12 of 16 layers kept (`stride:2@8`) it accepts
  0.60 (standard) / 0.61 (CompleteP), above early exit at the same cost (`first:12`: 0.50 / 0.52) and above plain
  `stride:2` (0.54 / 0.45, 8 kept). Still no speedup for the plain models: at 3/4 of the layers kept, the cost model
  breaks even at an acceptance of 0.89 with k = 4 drafts and 0.75 with k = 1 (half the layers: 0.74 and 0.50). Looped: `stride:2@8` accepts 0.89 but
  2 of 4 loops (`first:8`) remains the best draft (0.86 with half the layers).

### First cluster results (2026-11-04; FineWeb 2B, 512 x 16, AdamW lr 3e-4)
Analysed at different stages: CompleteP completed (step 7630, 2.0B tokens), looped 4 x 4 at step 5000 (1.3B),
standard at step 2300 (0.6B, slow T4). Figures `runs/fineweb_2b_figures/` (git-ignored). The analysis job ran the
code before `stride:S@K`.
- Training (val loss, nats/token, equal tokens): standard leads CompleteP at lr 3e-4 (0.66B: 3.176 vs 3.327; CompleteP
  reaches 3.18 at ~1.05B). Looped trails CompleteP by 0.18 at 1.31B (3.306 vs 3.125). CompleteP final: 3.048.
  The LR is not tuned for either preset (`cluster/submit_lr_sweep.py`).
- Laws: MLP-unit law of block l vs l+1 at the noise level in every model (energy 0.0002-0.0003), growing smoothly
  with the gap, 10-20x below each block's drift from init (0.003-0.005): continuous in depth for both presets.
  Standard: block 0's QK-head law is an outlier (0.19 to block 1); not in CompleteP (0.03). Heads: 8 per layer, noisy.
  Adjacent block functions still differ (cos 0.11 standard, 0.14 CompleteP, 0.02 looped).
- Activations: standard multiplies the norm by ~8 in block 0, then grows 4.6 -> 21. CompleteP: flat over the first
  half (0.42 -> 0.45), contributions grow with depth (0.18 -> 0.70), cosines negative in the middle (min -0.15 at
  block 7: the "erasing" phase of Csordás et al.). Looped: contributions shrink with the loops, cosines go from
  negative (loop 1) to +0.19 (loop 4).
- Speculative decoding: no draft gives a speedup. Best: looped, 3 of 4 loops (acceptance 0.83, 0.89x sampling,
  0.94x greedy); 2 of 4 loops fell from 0.86 (8M tokens) to 0.58. Plain models: 0.2-0.47. Skip-one scan: standard
  depends on block 0 (TV 0.8); CompleteP's first 4 blocks are the cheapest to skip (TV ~0.09) and its second half the
  most expensive (~0.3); looped: decreasing with depth.

## Open scientific choices (need a decision before campaign runs)
1. **Attention scale.** S1's "QᵀK/N" (width) vs S3's `1/head_dim`. Default `inv_head_dim`; see spec issue 4.
   Decided for the v2 campaign (2026-11-04): `inv_head_dim` for CompleteP, `inv_sqrt_head_dim` for standard, and
   `ffn_dim = 1408` for every preset (`configs/fineweb_2b_v2_*.json`). With head_dim fixed at 64 the two scales differ
   by a constant (1/64 vs 1/8), so the choice does not change width scaling; tune the LR with it.
2. Tokenizer and corpus for the LM study. The smoke test uses bytes on TinyStories-valid; the brief suggests a 32k vocabulary on SlimPajama.
3. Embedding and readout weight decay (S1 is silent). Default 0.
4. S2 audit still to do before the residual-network one-vs-two-layer control.

## Next (in order)
1. Fork mode: parent checkpoint → new run with recorded interventions and freeze masks. Weight-only early snapshots at steps 1, 2, 4, …, 128.
2. Coordinate check (probe A) across widths and depths at init and early steps, plus updates split by role (adaptive part vs decay part).
3. CUDA path: bf16 autocast, fused AdamW, SDPA kernel dispatch check, `benchmark` command.
4. JVP nonlinearity probe (C), with finite-difference validation.
5. `make_manifest`, `launch` (dry-run Slurm), `report`; RUNBOOK.md; DDP.

## Commands (run from `research/`)
```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch==2.8.* numpy pytest
.venv/bin/python -m pytest -q
.venv/bin/python -m depthlab prepare --source <TinyStoriesV2-GPT4-valid.txt> --out data/tinystories_bytes --val-every 50
.venv/bin/python -m depthlab report --config configs/smoke_cpu.json --set model.width=512 --set model.depth=8 --set model.ffn_dim=1408
.venv/bin/python -m depthlab train --config configs/smoke_cpu.json --run-dir runs/smoke --stop-at-step 80
.venv/bin/python -m depthlab train --run-dir runs/smoke --resume
.venv/bin/python -m depthlab evaluate --run-dir runs/smoke
.venv/bin/python -m depthlab probe --run-dir runs/smoke
```
