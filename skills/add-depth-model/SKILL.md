---
name: add-depth-model
description: Add a new language model (standard or looped / recurrent-depth / universal-transformer) to the Depth_utility analysis codebase - read its HF modeling code, write an explicit unrolled forward in src/models/, register it in configs/models.yaml, pass the logit-equivalence test and document the architecture in NOTES.md. Use this whenever the user wants to analyse another checkpoint (e.g. "add Ouro-2.6B", "can we run this on the MoR / Relaxed Recursive / retrofit-OLMo model", "support Gemma", "add a new looped model"), whenever a model fails to load in load_model, or when an equivalence test fails.
---

# Adding a model to the depth-analysis codebase

Every metric in this repo (skip effects, local effects, logit lens, erasure, depth score, linear
maps) runs on one abstraction: a model is a list of **unrolled steps** acting on a single stream
tensor `h` of shape `[B, T, d]` (`src/models/base.py`). Getting a new model right therefore means
exactly one thing: an explicit forward whose steps reproduce the original model bit-for-bit and
whose step boundaries are the places where interventions make sense. Hooks on shared modules are
not an option for looped models (they fire once per iteration and hide which iteration you are in),
which is why every architecture gets its own small adapter class instead.

## Workflow

1. **Pin the checkpoint.** Get the exact revision hash
   (`HfApi().model_info(id).sha`) and add an entry to `configs/models.yaml` with `hf_id`,
   `revision`, `type`, `adapter`, and for looped models `n_prelude / n_core / n_coda / r_default /
   r_sweep`. Download with `python scripts/download.py --models <key>`.

2. **Read the modeling code before writing anything.** For `trust_remote_code` models, copy the
   `.py`/`config.json` files to `references/remote_code/<org>__<name>@<sha10>/` and read the full
   forward path. Write down, in this order: embedding scaling; block structure (where each norm sits:
   pre-norm on the branch input, norm on the branch output, or a post-norm on the *stream*);
   prelude / core / coda split; recurrent-state initialization (random? seeded how?); input injection
   (what is concatenated / added, and is it the raw embedding or the prelude output?); per-iteration
   norms; how the KV cache is indexed across iterations; exit mechanism (learned gate, KL criterion).
   Diff it against a sibling model already supported (`diff` the two modeling files): most new
   checkpoints are forks of Huginn's `raven_modeling_minimal.py` or of an HF Llama/Qwen class, and
   the diff tells you exactly what changes. See `references/architectures.md` for the three families
   already implemented and their pitfalls.

3. **Pick or write the adapter.**
   - Standard HF decoder (Llama, Qwen2/3, Mistral, OLMo-2): `src/models/hf_decoder.py`. If the
     `model_type` is new, add it to `PRE_NORM` or `POST_SUBLAYER_NORM`, or add a branch in `step()`
     if its block differs (e.g. Gemma's extra norms / embedding scaling).
   - Raven family (Huginn, its r=1 twin, McLeish retrofits): `src/models/raven.py`, variant chosen
     by inspecting the first block (`norm_3` → sandwich, `attn.q_norm` → OLMo, else pre-norm).
   - Ouro-style whole-stack looping: `src/models/ouro.py`.
   - Anything else: subclass `UnrolledModel` and implement `embed`, `step`, `head`, `lens`,
     `reference_logits` (and `lens_kinds` if there is more than one lens). Register it in
     `src/models/registry.py`.

   Rules that keep every downstream metric valid:
   - **Call the model's own submodules** (`layer.self_attn`, `layer.mlp`, norms) instead of
     re-implementing math; that is what makes the equivalence exact.
   - **One step = one transformer block** (fill `parts` with `a`, `m`, `mid` so residual statistics
     work) or **one non-additive boundary op** (state init, injection adapter, per-iteration norm).
     Mark the latter `kind="boundary"`; its contribution is simply `out - in`.
   - Give recurrent steps `iteration=i` (1-based) and `block=j`; `iteration_units()` builds the
     iteration-level view from these fields, so get them right.
   - Per-sequence state (position embeddings, the injected embedding, the random initial state)
     lives in `ctx`. A step may write to `ctx` (e.g. Raven's `init` stores the prelude output for
     the adapters) because `run()` copies `ctx` per run. Broadcast batch-1 `ctx` tensors with
     `expand_batch`, since interventions run several cut positions as one batch.
   - **Random initial state must be reproducible**: generate it from a seeded CPU
     `torch.Generator` inside `embed(ids, seed)` so the clean run and every intervened run share it.
   - Use full-sequence causal attention with no KV cache (`attention_mask=None` + SDPA is causal in
     transformers 4.54; load HF models with `attn_implementation="sdpa"`, never eager with a None mask).

4. **Run the equivalence test** (Phase-0 acceptance: max |Δlogit| < 1e-4 in fp32):
   ```bash
   .venv/bin/python tests/test_equivalence.py --models <key> [--r 8] [--device cpu]
   ```
   Every model so far gives exactly 0.0. A small non-zero difference usually means a different
   attention kernel or dtype path; a large one means a structural mistake (wrong norm placement,
   wrong concat order in the adapter, missing embedding scale, ln_f applied the wrong number of
   times). For looped models, also test a second `r`.

5. **Document it in NOTES.md §2**: the exact forward as pseudo-code, which tensor is "the residual",
   which steps are boundaries, and anything the protocol's description of the model got wrong.
   Add the display name / family / comparison group to `MODELS` / `GROUPS` in `src/analysis.py`
   so it shows up in the figures and tables.

6. **Budget it** before running experiments: time one full pass (`scripts/` has no benchmark
   script; reuse the snippet in `references/architectures.md`) and add an `overrides:` entry in
   `configs/experiments.yaml` if the default sample sizes would take too long (see the
   `run-depth-experiments` skill).

## Pitfalls seen so far

- transformers ≥ 4.56 breaks Ouro's remote code; the venv pins 4.54.1. `datasets` must stay at
  4.0.0 to remain compatible with the huggingface_hub that 4.54.1 pins.
- Raven's original forward wants `num_steps` as a Python int, not a 0-d tensor.
- Huginn's `emb_scale` is a property computed from `n_embd` (√5280); the retrofit fork reads it from
  `config.init_values.embed_scale` (= 1). Don't hard-code either.
- Ouro's default HF forward exits at the first step whose cumulative exit probability reaches
  `exit_threshold=1.0`; compare against `exit_at_step=r-1` to get a deterministic reference.
