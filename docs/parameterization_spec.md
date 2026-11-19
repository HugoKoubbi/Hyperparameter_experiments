# Parameterization spec

Every scaling rule in `depthlab`, where it comes from, and which function implements it.
All rules are computed in one function, `depthlab/parameterization.py::scaling_for`.

## Pinned sources

| Id | Source | Version checked | What was read |
|---|---|---|---|
| S1 | Dey et al., *Don't be lazy: CompleteP enables compute-efficient deep transformers* | arXiv:2505.01618**v4** (19 Jan 2026) | Sec. 3 + Table 1, footnotes 1–3, App. D.1–D.5 (Eqs. 19–45), Table 4 (partial) |
| S2 | Yang et al., *Tensor Programs VI* | arXiv:2310.02244v5 | Not yet audited in this session (needed before the residual-branch control) |
| S4 | Qiu et al., *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free* | arXiv:2505.06708 (version not pinned) | Gate definition and positions G1/G5 only; its scaling with width/depth is not discussed there |
| S3 | EleutherAI/nanoGPT-mup, branch `completep` | commit `88458c3f063b5c3c573f87435dc91f680174f0da` (same as the brief; local clone at `~/Desktop/Code/CompleteP/nanoGPT-mup`) | `model.py` (`Block.forward`, `GPT.__init__`, `configure_optimizers`), `train.py` LR loop |

## Symbols

- `m_w = width / base_width`, `m_L = depth / base_depth`. S1 Sec. 3: `m_N = N/N_base`, `m_L = L/L_base`.
- **depth** = number of attention+MLP blocks; each block has two residual additions. S1 Sec. 3: "depth L (or 2L residual blocks to account for both MLP and attention blocks)".
- Default base: width 256, depth 2 (S1 Sec. 3: "N_base = 256, L_base = 2").
- `sigma_base` (`param.init_std`, default 0.02) is a **standard deviation**. S1 Table 1 writes variances (`σ²_base · m_N^-1`); S3 uses `init_std / sqrt(m_w)` as a std. These agree.
- `eta_base` = `optim.lr`; `eps_base` = `optim.eps` (Adam ε, default 1e-16 per S1 Sec. 3); `lambda_base` = `optim.weight_decay`. Adam ε and `model.norm_eps` are separate fields.

## Role table

Roles are assigned by `role_of(name)`; every trainable tensor must match exactly one role or construction fails.
Column "SP / μP / α" gives the multiplier on the base value per preset. α presets: `depth_mup_adamw` (α = 1/2), `completep` (α = 1), `alpha_family` (free α, experimental).

| Role (tensors) | Quantity | SP | μP | α presets | S1 location | S3 location | Implemented in |
|---|---|---|---|---|---|---|---|
| `embedding` (`embedding.weight`) | init std | σ | σ | σ | Table 1 "Emb. Init. Var."; fn. 1 | `_init_weights` | `scaling_for` → `init_parameters` |
| | LR | 1 | 1 | 1 | "Emb. LR" | `emb_params` lr_scale 1 | `rules["embedding"].lr_mult` |
| | Adam ε | ε | ε/m_w | ε/m_w | "AdamW ϵ (Emb. & Unemb.)", Eq. 40 | `emb_unemb_adam_eps` | `eps_io` |
| | WD | `embedding_weight_decay` | same | same | not specified in Table 1 | `weight_decay` (unscaled) | separate config field |
| `block_norm` (`blocks.*.attn_norm`, `mlp_norm`) | init | ones | ones | ones | "Pre-LN Init. Var." (S1 uses LayerNorm) | `LayerNorm` ones | `init_parameters` |
| | LR | 1 | 1 | m_L^(α−1) | "Pre-LN LR" | `hidden_ln_params` depth_lr_scaling | `depth_lr` |
| | Adam ε | ε | ε/m_w | ε/m_w · m_L^−α | "AdamW ϵ (Residual blocks)", Eq. 40 | `hidden_adam_eps` | `eps_block` |
| | WD | 0 | 0 | 0 | — (brief: no decay on norms) | 0 | fixed 0 |
| `hidden_matrix` (`w_qkv` [q\|k\|v rows], `w_out`, `w_gate_up` [gate\|up rows], `w_down`, attention gate `w_gate` when `attn_gate` is set; issue 8) | init std | σ | σ/√m_w | σ/√m_w | "Hidden Init. Var." | `init_std/sqrt(mup_width_multiplier)` | `rules["hidden_matrix"].init_std` |
| | LR | 1 | 1/m_w | m_w^−1 · m_L^(α−1) | "Hidden LR", Eq. 38 | `width_lr_scaling * depth_lr_scaling` | `depth_lr / w` |
| | Adam ε | ε | ε/m_w | ε/m_w · m_L^−α | "AdamW ϵ (Residual blocks)", Eq. 40 | `hidden_adam_eps` | `eps_block` |
| | WD | λ | λ·m_w | λ·m_w | "Hidden WD"; App. D.4 (no depth factor) | completep: `weight_decay / width_lr_scaling`; **μP: λ unscaled** | `o.weight_decay * w` |
| residual branches | forward multiplier on each attention and MLP output | 1 | 1 | m_L^−α | "MHA/MLP Residual"; Eq. 2 | `Block.residual_scaling` | `Scaling.residual_multiplier` → `Block.forward` |
| `final_norm` (`final_norm.weight`) | init / LR | ones / 1 | ones / 1 | ones / 1 | "Final-LN Init. Var./LR" | `final_ln_params` | `rules["final_norm"]` |
| | Adam ε | ε | ε/m_w | ε/m_w | **not specified**; grouped with output as in S3 | `emb_unemb_adam_eps` | `eps_io` |
| `readout` (`readout.weight`, untied) | init std | σ | σ | σ | "Unemb. Init. Var." | tied to `wte` in S3 | `rules["readout"].init_std` |
| | LR | 1 | 1 | 1 | "Unemb. LR" | (tied) | `lr_mult = 1` |
| | Adam ε | ε | ε/m_w | ε/m_w | "AdamW ϵ (Emb. & Unemb.)" | (tied) | `eps_io` |
| | WD | `readout_weight_decay` | same | same | not specified | (tied) | separate config field |
| | forward multiplier on logits | 1 | 1/m_w | 1/m_w | "Unemb. Fwd." | `x *= output_alpha / width_mult`, **only when targets given** | `Transformer.forward`, every call |
| hidden bias | LR | 1 | 1 | m_L^(α−1) | "Hidden Bias LR" | `hidden_bias_params` | **unused**: model is bias-free; `validate` rejects `bias=true` |
| attention logits | scale | config | config | config | Sec. 3 "QᵀK/N" | `1 / k.size(-1)` | `attention_scale(cfg)` |

The LR schedule is one scalar `s(tokens)` (warmup, then linear decay as in S1 Sec. 3). Each group's LR is `eta_base · s · lr_mult`, with `lr_mult` stored in the group and checked on resume (`optim.set_lr`, `optim.check_groups`). PyTorch AdamW applies decay as `p ← p − lr·λ·p`, so the decay per step on hidden matrices is `eta_base·s·λ_base·m_L^(α−1)`, as App. D.4 derives.

## Known issues and how they are resolved

1. **Adam ε correction (S1 v4).** v4 footnote 3 corrects the Emb./Unemb. ε to `ε_base·m_N^−1`, which matches Eq. 40. S3 commit `3904404` ("Update adam_eps scaling to reflect Table 1 and equation 40") made the same fix, and the pinned commit `88458c3` includes it. Implemented as `eps_io` / `eps_block`. Older tables or code that use one global ε change the experiment.
2. **μP hidden weight decay.** S1 Table 1 gives `λ·m_N` for μP; S3's μP-only branch leaves λ unscaled. **We follow the paper.** `test_multipliers_match_table1` pins this. Initial transfer sweeps use λ = 0, so this does not confound them.
3. **S3 readout scaling at inference.** S3 multiplies by `1/m_w` only when `targets` is given; its inference path does not. Here `Transformer.forward` has one path; `test_logits_identical_across_modes_and_readout_multiplier_applied` checks it.
4. **Attention scale: unresolved, recorded per run.** S1 Sec. 3 writes "QᵀK/N … as proposed in [5]" and uses N for model width everywhere, with d_head = 64 fixed. Read literally, the per-head logit is multiplied by `1/width`, which shrinks as width grows even though head dim is fixed. S3 uses `1/head_dim`. For d_head = 64 at base width 256 these are 1/64 vs 1/256. Three options are implemented (`model.attn_scale`): `inv_head_dim` (S3; the default), `inv_width` (literal S1), `inv_sqrt_head_dim` (standard). The numeric value is in every `param_report`. **A run cannot be called a reproduction of S1 until this is resolved**, e.g. by asking the authors or matching S1's coordinate check (Table 4, Fig. 7: σ = 0.06, η = 2e-3, B = 4, 10 steps).
5. **Final norm ε group.** S1 does not say; we follow S3 (embedding/readout ε).
6. **μP is not α = 0.** Setting α = 0 in the depth formula would give hidden LR `m_L^−1`. `mup` instead has no depth factors at all (`depth_scaled = False`).
7. **Base equivalence.** At `m_w = m_L = 1`, all five presets give identical rules, init, groups and logits (`test_base_model_equivalence_across_presets`).
8. **Attention gate role: our choice.** S1 has no gate and S4 does not discuss width/depth scaling, so the role of `blocks.*.attn.w_gate` (`attn_gate_dim × width`) is not taken from either source. It is assigned `hidden_matrix`: it sits inside a residual branch (so it gets the depth LR factor and the block ε), and like q/k/v it maps the normed block input to logits, so σ/√m_w init keeps the gate pre-activations Θ(1) as width grows and the Adam LR 1/m_w is the μP rule for any weight whose fan-in scales with width. The `headwise` gate has n_heads = width/head_dim rows, so both of its dimensions scale with width, like a hidden matrix. The `tokenwise` gate has one row, which is a readout-like shape; μP would init such a weight at variance ∝ 1/fan_in², so the gate would start at exactly ½ in the wide limit. We keep the hidden-matrix init instead. The gate does not rescale an output (`forward_multiplier` 1). Under Muon the gate is orthogonalized with the other hidden matrices. A non-gated model keeps its exact parameters, init RNG stream, config hash and report (`test_plain_configs_keep_the_hash_and_report_saved_before_loops_and_gates`).

## Not yet specified

- Embedding/readout weight decay (S1 silent): separate fields, default 0.
- Input/output tunable multipliers (S3 `mup_input_alpha`, `mup_output_alpha`): not implemented; both are 1.
- Conventional GPT-2 baseline with `std/sqrt(2·n_layer)` residual-projection init (S3 non-μP path): not implemented. It would be a separate preset, not `sp_paper`.
- S2 audit (optimizer-dependent depth rules, block-depth limits): pending.

## Complete^(d)P options (added 2026-11-18; all off by default, old configs keep their hash and report)

Source S5: Mlodozeniec et al., *Completed Hyperparameter Transfer across Modules, Width, Depth, Batch & Duration*,
arXiv:2512.22382v1, Table 1 (p. 5), App. B.1-B.3, Sec. 2.2-2.3.

| Option | Effect | S5 location |
|---|---|---|
| `param.preset = complete_d_p` (needs `param.alpha`) | as `alpha_family`, except unembedding: no forward factor, init std `sigma/m_w` (variance m_N^-2), LR `1/m_w`, WD `readout_weight_decay * m_w`, AdamW eps unscaled; final-norm eps unscaled | Table 1 "Unemb.", "Output weights/biases/norms"; B.3 |
| `model.norm = layernorm` | LayerNorm with gain and bias (fp32) for block, final and QK norms (QK: gain only); biases init 0, same role (LR, eps, no WD) as their gain | Table 1 "Hidden biases/norms" |
| `model.qk_norm = true` | per-head norm of q and k before RoPE, gain of size head_dim shared by the heads; role `qk_norm`: LR `m_L^(alpha-1)`, eps `eps * m_L^-alpha` (no width factor), no WD | Table 1 "QK norms"; B.1 |
| `optim.z_loss = c` | training objective `CE + c * mean(logsumexp(logits)^2)`; logged and validation loss stay CE | Sec. 2 (coefficient not stated; we use 1e-4) |
| `param.base_batch_tokens`, `param.base_train_tokens` | `m_B`, `m_D`; every LR and WD x sqrt(m_B/m_D), every eps x sqrt(m_D/m_B), (1 - beta) x m_B/m_D | Table 1 right column; Sec. 2.2-2.3 |
| `optim.decay = cosine \| wsd`, `optim.decay_fraction` | half-cosine to `min_lr_ratio`; warmup-stable-decay with a linear decay over the last `decay_fraction` | S5 uses cosine; WSD for horizon studies |
| `train.log_grad_noise = true` | logs mean squared gradient norm of the first microbatch and of the full batch since the last log (gradient noise scale) | McCandlish et al. 2018 |

Not taken from S5: the attention scale (S5 does not state it; we keep `inv_head_dim`), per-module HP multipliers,
weight decay on norms ("Rest x1" in S5's table; we keep 0 on norms).
