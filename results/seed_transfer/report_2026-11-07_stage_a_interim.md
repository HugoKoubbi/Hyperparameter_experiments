# Seed-transfer campaign: interim report (pilot + Stage A, 3 of 8 seeds)

2026-11-07. Protocol: `docs/seed_conditioned_transfer_campaign.md`. Statistics: `stage_a/analysis.json`
(`cluster/seed_transfer_analysis.py`); figures are drawn from that file only.

**Status.** Pilot: 8/8 runs complete. Stage A: 118/280 complete, 3 running, 159 not started. Seeds 0–2 are
complete (35 runs each) and are the only ones analysed. Seed 3 is partial and excluded. The deep pilot and the
initialization Monte-Carlo were not submitted; the init Monte-Carlo below is a local 32-seed run.

## Main results

| Question | Result (3 seeds; 95% paired seed bootstrap) | Label |
|---|---|---|
| Base LR at the proxy depth L0 = 8 | Pilot optimum η_base = 4e-3 (one seed, 8 LRs); Stage A agrees (quadratic vertex at ×0.94 [0.86, 1.05]) | supported |
| H1, transfer 8 → 16, α = 0.5 | Optimum shift +0.18 log2 [−0.04, +1.60]; regret of the proxy LR 0.035 [0.00, 0.11] nats | inconclusive (consistent with transfer) |
| H1, transfer 8 → 16, α = 0.75 | Shift +0.28 log2 [−0.26, +1.32]; regret 0.000 [0.00, 0.10] | inconclusive (consistent with transfer) |
| H1, transfer 8 → 16, α = 1 | Optimum moves up: shift +1.13 log2 [+0.61, +2.85], i.e. ≥ 1.5× the proxy LR, at the grid's upper edge; regret only 0.033 [0.00, 0.11] (flat landscape at high LR) | not supported for the optimum's location |
| H1, transfer 8 → 4, all α | Optimum below the grid (≤ ×0.5) for every α; regret 0.111 [0.09, 0.14] (α = 0.5), 0.084 [0.00, 0.11] (0.75), 0.137 [0.08, 0.14] (1) | not supported (α = 0.5, 1); inconclusive (0.75) |
| H3 at initialization: fluctuation ∝ L^(0.5−α) | Exponents 0.05 / −0.22 / −0.51 for α = 0.5 / 0.75 / 1 (prediction 0 / −0.25 / −0.5); local, 32 seeds | supported |
| H3 after training: seed spread smaller at α = 1 | Pooled seed sd 0.021 (L = 4) and 0.024 (L = 16) for α = 1, vs 0.033 / 0.065 (α = 0.5) and 0.050 / 0.063 (α = 0.75) | inconclusive (suggestive) |
| Persistent seed quality within a depth (needed for H5) | Seed main effect explains 2–39% of the seed-related variance; 20% is expected with no persistent effect | not supported so far |
| H2 seed-conditioned transfer | Not tested: initializations are not coupled across depths | — |

Best seed-mean losses decrease with depth: 3.93–3.95 (L = 4), 3.77 (L = 8), 3.66–3.69 (L = 16). No run diverged.

![Stage A landscapes](stage_a/fig1_landscapes.png)

![Optimum vs depth](stage_a/fig2_optimum_vs_depth.png)

**Reading.** Moving up (8 → 16), α = 0.5 and 0.75 keep the optimum within a factor ~1.2 of the proxy's. α = 1
pushes it to larger LRs, beyond the grid. Moving down (8 → 4), every rule needs a smaller LR than the grid
contains. In η_base units the optimum grows with depth under all three rules, fastest for α = 1. L = 4 is
below the reference depth, where depth-limit rules are least expected to hold, so the upward direction is the
relevant one.

## Seed variability: an early-training event

![Early start](stage_a/fig3_early_start.png)

- **Typical size.** The seed-to-seed sd is 0.02–0.07 nats. The LR effect across the grid is 0.10–0.17 nats.
- **Heavy tail.** In some cells one seed ends about 0.15 nats away from the others: L = 8 at ×1.5, L = 16 at ×2
  for α ≤ 0.75, and L = 4 at ×0.75. These runs show no spikes and no divergence. They start slowly (or, in one
  case, fast) and keep a roughly parallel gap to the end.
- **Determined early.** Over all 118 completed runs, a run's deviation from its cell mean at step 250 (16% of
  training) predicts its final deviation: r = 0.70, r² = 0.50, slope 0.26. Half of the final seed variance is
  fixed by then, and about a quarter of the early gap survives to the end at this horizon.
- **None of the six runs that deviate by more than 0.08 nats is α = 1.** At L = 16 its three ×2 runs end within
  0.03 of each other, which is why its seed sd is lowest.
- **Seeds are not consistently good or bad across LRs** at a fixed depth (table row above). At this horizon the
  seed effect behaves like a run-level event, not a stable property of the initialization.

## Initialization Monte-Carlo (local check)

![Init Monte-Carlo](stage_a/fig4_init_mc.png)

Settings: deep family (width 512, 16 heads of 32), L = 8–64, 32 seeds, 4 × 128 tokens from the local
`fineweb_30k` sample, forward passes only.
- **α = 0.5:** the random increment of the residual stream stays O(1) as L grows.
- **α = 1:** it shrinks as L^(−1/2), as predicted.
- **Convergence of expectations:** E[token cosine] converges at α = 0.5. Its successive differences (0.023,
  0.016, 0.012) shrink more slowly than 1/L. That is not conclusive with 32 seeds and four depths; the planned
  256-seed run (L up to 128) will settle it. Table: `init_mc_deep_local32/summary.md`.

## Caveats

- **Three seeds.** A 3-seed bootstrap has only 10 distinct resamples, so the intervals are coarse.
  Seeds 3–7 are still running.
- **Short horizon.** 50M tokens per run; the optimal LR depends on the horizon.
- **Grid too narrow.** It does not bracket the optimum at L = 4 (all α) or at L = 16 for α = 1.
- **Hardware noise floor 0.009 nats.** The pilot's 4e-3 run and the identical Stage A run ran on different GPU
  types and end at 3.821 vs 3.830.

## Next steps

1. Let Stage A finish (seeds 3–7: 159 runs, about 60–70 GPU-hours at the observed GPU mix), then re-run
   `cluster/seed_transfer_analysis.py --plot`.
2. Bracket every optimum. Add a small stage with ×0.25 and ×0.35 at L = 4 and ×3 and ×4 at L = 16 (α = 1),
   same seeds.
3. Submit the deep pilot and the 256-seed initialization Monte-Carlo.
4. Characterise the early event: evaluate every 25 steps over the first 500, for a few slow- and fast-start
   pairs.
5. Stage B (coupled initialization). Seed effects here are an early event and not persistent across LRs, so a
   coupling must align the early dynamics to have a chance. Decide once Stage A is complete.
6. Variance of the transfer error over head dimension x width (protocol H10, Stage S: `var`). For d_head in {16, 32, 64}
   and width in {128, 256, 512}, measure how the seed-to-seed variance of each seed's own optimum shift (8 -> 16)
   changes as the width grows, at alpha = 0.5 (alpha = 1 as control). Use >= 8 seeds and duplicate runs to subtract
   the hardware noise floor.

## Run details (protocol reporting)

| Item | Value |
|---|---|
| Model | Width 256, 4 heads of 64, SwiGLU 704, context 512, vocab 4096. Depth 4 / 8 / 16: 5.3M / 8.5M / 15.0M parameters |
| Parameterization | `alpha_family`, base width 256, base depth 8: hidden LR × (L/8)^(α−1), branch × (L/8)^(−α), block Adam ε × (L/8)^(−α). At L = 8 all α are identical and those runs are shared |
| Initialization coupling | None. The init seed integer is shared across depths (`same_integer`), but the draws are not aligned |
| Data | FineWeb 2B (BPE 4096), data seed 0 for every run: same batches in the same order, same validation windows (256 × 512 tokens) |
| Training | 49,971,200 tokens (1,525 steps of 32,768 tokens). AdamW (β = 0.9 / 0.95, weight decay 0.1), no clipping, 10% warmup, linear decay to 0.1× |
| LR grid | η_base = 4e-3 × {0.5, 0.75, 1, 1.5, 2} |
| Seeds | 3 seed families (0–2), paired across LRs and depths |
| Intervals | Student-t for means; paired seed bootstrap (4,000 resamples) for optimum, shift and regret. Optimum = vertex of a quadratic in log2(LR) fitted to the seed-mean landscape |
| Compute | Training-loop wall time: pilot 2.0 GPU-h, Stage A 49.8 GPU-h so far. GPUs ran at 1.5 or 8.8 TFLOP/s (67 / 51 runs) |
| Failed / diverged | 0 / 0 |
