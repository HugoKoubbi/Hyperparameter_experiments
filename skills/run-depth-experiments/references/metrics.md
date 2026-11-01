# Metric semantics (official CMP25 code = ground truth)

Source: `third_party/llm_effective_depth/analysis/` @ 393e5c7. Discrepancy table: NOTES.md §3.

## Skip effects (`src/interventions/skip.py`, CMP25 `analyze_future_effects.test_effect`)
- Unit k = span of steps [a, b). Skip at positions P: h_b[P] := h_a[P]; run from b.
- Position 0 never intervened (`no_skip_front=1`).
- current: P = [1:], measure all positions. future (cut t): P = [1, t), measure [t:].
- Cuts (future, GSM8K): `range(8, T-4, 8)` shuffled with `random.Random(123)` (stateful across
  prompts), first 4.
- Effect on unit k' > k: ‖c'_{k'} − c_{k'}‖ / max(‖c_{k'}‖, 1e-6), c = unit out − in; per prompt
  max over cuts × measured tokens (CMP25) and mean. Diagonal: 1 for current, 0 for future.
  Not clipped (plots clip to [0, 1]).
- Output effect: ‖softmax(y') − softmax(y)‖₂ at measured positions.

## Local effects (`local_effect.py`, CMP25 `test_local_effect`)
For removed step s and every u ≥ s: log contribution of u, then reset the whole output of u:
clean_out_u − c_s at P, clean_out_u everywhere else (official `merge_io(..., raw_out_logs[i], t)`
uses the *clean* output as the second argument). Nothing propagates; future positions show only
the direct attention effect. (Easy to get wrong: un-reset future positions give a dense,
saturated map instead of CMP25's sparse spots.)

## Logit lens (`metrics/logit_lens.py`, CMP25 `logitlens.py`)
KL(lens ‖ final) = Σ p_lens (log p_lens − log p_final), mean over positions (we also store
KL(final ‖ lens)); top-5 overlap = |top5 ∩ top5_final| / 5. Applied to every stream state u = 0..U.

## Erasure (`erase.py`, CMP25 `token_skip.measure_token_skip`)
h̃_u = mean over batch & time of 10 held-out GSM8K prompts. For each u = 0..U and position t:
h_u[t] := h̃_u, run on, record max over answer-predicting logits of ‖Δp‖₂.

## Depth score (`metrics/depth_score.py`, CMP25 `skip_max_depth.py`)
Future skip effects with cuts: MQuAKE = [answer start]; MATH = 4 answer positions from
`range(0, len(answer)-4, 4)` (rng `Random(12345)`). Importance e_s = Σ_l R[s, l] / max(K−1−s, 1)
(R = max over prompts, or mean); logit importance = output change. d = Σ s e_s / Σ e_s; relative
d / K. MATH = intermediate_algebra, levels 1–5, Random(42) shuffle; MQuAKE-Remastered CF3k.

## Linear maps (`metrics/linear_maps.py`)
Ridge with bias, λ = 1e-4 · mean diag(XᵀX); C4 validation docs, ≤256 tokens, BOS dropped,
last 20 % of docs held out; error = mean over tokens of ‖ŷ − y‖ / ‖y‖ (CMP25) and the centered
‖ŷ − y‖ / ‖y − ȳ‖. Read the centered one for the diagonal: high-norm token-constant directions make
one target column "best" for every source under the raw ratio. CMP25 used SGD-trained
`nn.Linear` on C4 train.

## Cost (unrolled-step evaluations per prompt)
- skip / local, step resolution: U(U+1)/2 × (B = #cuts, batched).
- skip, iteration resolution: Σ_k (U − b_k) ≈ r²·n_core/2 for looped models.
- erasure: Σ_u (U − u) × ⌈T/32⌉ batches of up to 32 positions.
- lens: (U+1) vocab projections (expensive for 150k vocabularies).
Wall time ≈ steps × ms/step × (B·T / 300) on the M4.
