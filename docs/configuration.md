# Configuring experiments

The JSON config separates the model, data, scaling, optimizer, and training schedule.
Start from `configs/smoke_cpu.json` or `configs/muon_cpu.json`.

## Data

`data.manifest` selects the dataset. A manifest is created from a UTF-8 text corpus with:

```bash
python -m depthlab prepare \
  --source /path/to/corpus.txt \
  --out data/my_corpus \
  --val-every 50
```

Then point the config at `data/my_corpus/manifest.json`. Documents in the source must be
separated by `<|endoftext|>`.

The default byte tokenizer needs no extra training and uses `vocab_size: 257`. To train a
Byte-Pair Encoding tokenizer on the training documents only:

```bash
python -m depthlab prepare \
  --source /path/to/corpus.txt \
  --out data/my_corpus_bpe \
  --tokenizer bpe \
  --vocab-size 8192 \
  --min-frequency 2 \
  --val-every 50
```

This writes `tokenizer.json`, `train.bin`, `val.bin`, and `manifest.json`. Set the model
vocabulary to the actual `tokenizer.vocab_size` recorded in the manifest (usually the requested
size, but it can be smaller for a small corpus). The tokenizer is trained only on training
documents, so validation text does not influence its merges.

The effective batch is:

```text
microbatch_sequences * context_length * accumulation_steps * world_size
```

## Model size

Use `model.d_model` for the transformer hidden dimension. It is the standard name used by
most transformer implementations:

```json
"model": {
  "d_model": 512,
  "depth": 16,
  "head_dim": 64,
  "ffn_dim": 1408
}
```

`model.width` remains accepted as a compatibility alias for older configurations. Do not set
both to different values; configuration validation rejects that as ambiguous. Internally,
`d_model` is normalized to `width` because the model implementation uses the latter name.

## Gated attention

`model.attn_gate` multiplies the attention branch by a sigmoid gate computed from the block input
(Qiu et al. 2025, arXiv:2505.06708):

```json
"model": {
  "attn_gate": "headwise",
  "attn_gate_position": "sdpa_output"
}
```

- `attn_gate`: `none` (default), `headwise` (one gate per token and head, `n_heads × d_model` weights
  per block) or `tokenwise` (one gate per token, shared by all heads, `1 × d_model` weights per block).
- `attn_gate_position`: `sdpa_output` (default; gates each head's output before the output projection,
  the paper's G1), `dense_output` (gates the output projection, G5; `headwise` then gates blocks of
  `head_dim` channels), or `query` / `key` / `value` (gates that projection per head before attention;
  a query or key gate acts as a per-token softmax temperature). It is an error to set it without a gate.

The gate works with `loop_count`: the gate weights are shared across loops like the rest of the block. Its
weights follow the hidden-matrix scaling rules (see `parameterization_spec.md`, issue 8). Probes record
`blockN.attn.gate_score` (the sigmoid values). Configs without these keys keep their hash, so older runs still resume.

### Attention sinks

Every evaluation also measures the attention sink of each block on the fixed probe windows: the mean attention
probability that queries at positions t ≥ 1 put on position 0 (mean over heads and probe sequences). It is logged as
`attn_sink/<block>` and their mean `attn_sink` (metrics.jsonl and W&B), printed in the job log at each eval, and
tabulated per block (with the strongest head) by `python -m depthlab probe`. Uniform attention gives
`(H_T − 1)/(T − 1)` with `H_T` the harmonic number: about 0.011 at a probe length of 512 and 0.035 at 128. Values far
above that mean a sink; Qiu et al. report about 0.47 without a gate and 0.05 with one, for much larger models.

## Scaling

Use `"preset": "standard"` for ordinary transformer scaling, `"mup"` for width scaling,
or `"completep"`/`"depth_mup_adamw"` for the depth-aware research parameterizations.
`base_width` and `base_depth` define the reference model used by the research presets.

## Optimizers

Use `"name": "adamw"` for AdamW. Use `"name": "muon"` for Muon on hidden matrices and
AdamW on embeddings, normalization weights, and the readout. `muon_lr` and
`muon_weight_decay` control the hidden-matrix groups; `lr`, `eps`, and `weight_decay`
control the AdamW groups.

The `adam_h` name is reserved and fails explicitly until its exact update rule is specified.
This avoids silently running a different algorithm under an ambiguous name.

## Weights & Biases

W&B logging is opt-in. Add this section to a config:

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

Authenticate on the cluster without putting credentials in a config:

```bash
.venv/bin/wandb login
```

Training and validation metrics, the resolved config, dataset hash, and parameter report are
logged. Set `save_checkpoints` to `true` only when checkpoint artifact uploads are desired;
checkpoints can be large. W&B runs use the training `run_id`, so resuming the same run directory
continues the same W&B run.
