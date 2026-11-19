"""Training throughput of one configuration under different execution settings, on the current GPU.

The global batch (sequences per optimizer step) is part of the experiment and stays fixed; what changes is how it is
computed. For every microbatch that divides the global batch and every execution variant the GPU supports, this
runs real optimizer steps (real data stream, the same step as depthlab/train.py: accumulate, clip-norm, AdamW) and
records tokens/s, seconds per step and peak memory. Out-of-memory settings are recorded as such.

Variants, and what they do to the numerics:
  fp32          the campaign's setting: strict fp32 matmuls.
  tf32          fp32 storage, TF32 tensor-core matmuls (10-bit mantissa products; GPUs with compute capability >= 8).
  bf16          bf16 autocast (train.precision = bf16_autocast; compute capability >= 8).
  fp16          fp16 autocast with dynamic loss scaling (tensor cores on T4 and A6000; compute capability >= 7;
                not yet a train.precision option: the benchmark tells whether it is worth adding).
  compile       torch.compile of the model, fp32 (Triton: compute capability >= 7; not on Pascal P4s).
  compile_tf32  both.
  compile_bf16  compile + bf16 autocast (compute capability >= 8).
  compile_fp16  compile + fp16 autocast with loss scaling (compute capability >= 7).
  fp32_ref      fp32 again (put it first and last to measure drifting clocks, e.g. a throttling T4).
Changing only the microbatch keeps the arithmetic but changes the summation order of the accumulated gradient:
not bitwise identical to the original runs, statistically equivalent. Every other variant changes the rounding of
each operation. Runs compared with each other (same seed, pathwise) should share one setting.

  .venv/bin/python cluster/throughput_bench.py --config configs/seed_transfer/stage_a/a1_L16_s0_x1.json \
      --out results/throughput/bench_<gpu>_L16.json
  (on the cluster: cluster/sbatch/throughput_bench.sbatch, one job per GPU type)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depthlab.config import load  # noqa: E402
from depthlab.data import TokenStream  # noqa: E402
from depthlab.model import lm_loss  # noqa: E402
from depthlab.optim import lr_scale, set_lr  # noqa: E402
from depthlab.train import build, precision_context  # noqa: E402

VARIANTS = ("fp32", "tf32", "bf16", "fp16", "compile", "compile_tf32", "compile_bf16", "compile_fp16", "fp32_ref")


def device_info(dev: str) -> dict:
    if dev == "cuda":
        p = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "name": p.name, "capability": f"{p.major}.{p.minor}",
                "memory_gb": round(p.total_memory / 2**30, 2)}
    return {"device": dev, "name": dev, "capability": None, "memory_gb": None}


def supported(variant: str, dev: str) -> bool:
    if dev != "cuda":
        return variant in ("fp32", "fp32_ref")
    major = torch.cuda.get_device_properties(0).major
    if variant in ("tf32", "bf16"):
        return major >= 8
    if variant in ("compile", "fp16", "compile_fp16"):
        return major >= 7
    if variant in ("compile_tf32", "compile_bf16"):
        return major >= 8
    return True


def sync(dev: str) -> None:
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def run_one(config: str, overrides: list[str], dev: str, mb: int, global_seqs: int, variant: str,
            warmup: int, steps: int) -> dict:
    accum = global_seqs // mb
    precision = "bf16_autocast" if variant in ("bf16", "compile_bf16") else "fp32"
    cfg = load(config, [*overrides, f"data.microbatch_sequences={mb}", f"data.accumulation_steps={accum}",
                        f"train.device={dev}", f"train.precision={precision}", "logging.wandb=false"])
    tf32 = variant in ("tf32", "compile_tf32")
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    row = {"microbatch": mb, "accumulation": accum, "variant": variant}
    model = opt = forward = None
    try:
        model, _, opt = build(cfg, dev)
        forward = torch.compile(model) if variant.startswith("compile") else model
        stream = TokenStream(cfg.data.manifest, cfg.model.context_length, cfg.data.data_seed)
        params = [p for p in model.parameters() if p.requires_grad]
        fp16 = variant in ("fp16", "compile_fp16")
        scaler = torch.amp.GradScaler("cuda") if fp16 else None
        cursor, tokens, data_s = 0, 0, 0.0
        t_compile = None

        def step():
            nonlocal cursor, tokens, data_s
            set_lr(opt, cfg.optim.lr, lr_scale(tokens, cfg))
            for _ in range(accum):
                t = time.perf_counter()
                x, y = stream.batch(cursor, mb)
                data_s += time.perf_counter() - t
                cursor += mb
                with (torch.autocast("cuda", dtype=torch.float16) if fp16 else precision_context(cfg)):
                    logits = forward(x.to(dev))
                    loss = lm_loss(logits, y.to(dev))
                del logits
                (scaler.scale(loss / accum) if fp16 else loss / accum).backward()
            if fp16:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, float("inf"))
            if fp16:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            tokens += cfg.global_batch_tokens

        t = time.perf_counter()
        for _ in range(warmup):
            step()
        sync(dev)
        t_warm = time.perf_counter() - t
        data_s = 0.0
        t = time.perf_counter()
        for _ in range(steps):
            step()
        sync(dev)
        elapsed = time.perf_counter() - t
        row.update(status="ok", s_per_step=elapsed / steps, tokens_per_s=steps * cfg.global_batch_tokens / elapsed,
                   data_s_per_step=data_s / steps, warmup_s=t_warm,
                   run_hours_1525=1525 * elapsed / steps / 3600,
                   peak_gb=torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None)
    except torch.OutOfMemoryError:
        row.update(status="oom")
    except Exception as e:  # e.g. Triton unavailable: record and move on
        row.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
    finally:
        del model, opt, forward
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
        torch._dynamo.reset()
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[], help="config override, e.g. model.depth=16")
    p.add_argument("--microbatches", type=int, nargs="+", default=None, help="default: divisors of the global batch >= 4")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS[:6]), choices=VARIANTS,
                   help="run in the order given (a variant may repeat, e.g. fp32_ref first and last)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    base = load(args.config, [*args.set, f"train.device={dev}"])
    global_seqs = base.data.microbatch_sequences * base.data.accumulation_steps
    mbs = args.microbatches or [m for m in (4, 8, 16, 32, 64, 128) if global_seqs % m == 0 and m <= global_seqs]
    info = {**device_info(dev), "torch": torch.__version__, "config": args.config, "overrides": args.set,
            "global_sequences": global_seqs, "context": base.model.context_length,
            "shape": {"width": base.model.width, "depth": base.model.depth, "head_dim": base.model.head_dim},
            "original_microbatch": base.data.microbatch_sequences}
    print(json.dumps(info), flush=True)
    rows = []
    for variant in args.variants:
        if not supported(variant, dev):
            continue
        for mb in mbs:
            r = run_one(args.config, args.set, dev, mb, global_seqs, variant, args.warmup, args.steps)
            rows.append(r)
            if r["status"] == "ok":
                print(f"{variant:13s} mb {mb:3d} x{r['accumulation']:2d}: {r['tokens_per_s']:9.0f} tok/s  "
                      f"{r['s_per_step']:6.3f} s/step  run {r['run_hours_1525']:5.2f} h  peak "
                      f"{r['peak_gb'] if r['peak_gb'] is None else round(r['peak_gb'], 2)} GB  data {r['data_s_per_step']*1e3:.1f} ms/step",
                      flush=True)
            else:
                print(f"{variant:13s} mb {mb:3d}: {r['status']} {r.get('error', '')}", flush=True)
            if r["status"] == "oom":  # larger microbatches will not fit either
                break
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**info, "results": rows}, indent=1))


if __name__ == "__main__":
    main()
