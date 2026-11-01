# Implemented architecture families (details in NOTES.md §2)

| Family | Adapter | Block | Stream additive? | Boundary steps | Lens |
|---|---|---|---|---|---|
| Llama / Qwen2 / Qwen3 | `hf_decoder` (PRE_NORM) | `h + attn(ln1 h)`, `h + mlp(ln2 h)` | yes | none | `lm_head(norm h)` |
| OLMo-2 | `hf_decoder` (POST_SUBLAYER_NORM) | `h + ln(attn h)`, `h + ln(mlp h)` | yes | none | same |
| Huginn-0125 / twin | `raven` (sandwich) | `norm_2(h + attn(norm_1 h))`, `norm_4(· + mlp(norm_3 ·))` | **no** (post-norm on stream) | `init`, `A_i` adapter, `lnR` | direct `ln_f→head`; coda `ln_f→coda→ln_f→head` |
| Retrofit Llama/TinyLlama | `raven` (prenorm) | parent's pre-norm block | yes | `init`, `A_i` | direct; coda (no ln_f before coda) |
| Retrofit OLMo-2 | `raven` (olmo) | parent's OLMo-2 block + q/k norm | yes | `init`, `A_i` | same |
| Ouro | `ouro` | `h + n2(attn(n1 h))`, `h + n4(mlp(n3 h))` | yes inside an iteration | `N_i` (final norm on the stream every iteration) | native per-step head `lm_head(h)` after `N_i`, else `lm_head(norm h)` |

## Timing snippet (fp32, MPS)

```python
import time, torch, sys; sys.path.insert(0, ".")
from src.models.registry import load_model
um = load_model("<key>", r=None)
ids = torch.randint(100, 10000, (1, 300), device=um.device)
h0, ctx = um.embed(ids)
with torch.no_grad():
    um.run(h0, ctx, end=4); torch.mps.synchronize(); t = time.time()
    um.run(h0, ctx); torch.mps.synchronize()
print((time.time() - t) / um.U * 1000, "ms per step")
```
Measured on the M4 (T=300, B=1): Qwen2.5-1.5B 11 ms/step, Ouro-1.4B 13 ms/step,
Huginn ≈ 80 ms/step (5280-wide blocks). B=4 costs ~4×.
