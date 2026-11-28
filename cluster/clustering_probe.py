"""Token clustering across layers, measured as in the attention-dynamics papers of Rigollet and coauthors.

Geshkovski, Letrouit, Polyanskiy, Rigollet, "A mathematical perspective on Transformers" (arXiv 2312.10794), Fig. 1:
histogram of the pairwise inner products <x_i, x_j> (i != j) of the normalized tokens of one prompt, at every layer;
clustering shows as mass growing at 1. Karagodin, Ge, Polyanskiy, Rigollet, "Normalization in attention dynamics"
(arXiv 2510.22026): in Pre-LN the state x_i = r_i theta_i is unnormalized, the attention sees theta_i = x_i / |x_i|, and
the angular speed is divided by r_i, so tokens cluster polynomially in depth (Var ~ t^-2 in their toy model) instead of
exponentially (Post-LN). Their intra-cluster variance: Var = (1/n) sum_k |theta_k - mean theta|^2 = 1 - |mean theta|^2.

Our models are Pre-LN with RMSNorm without centring, so theta = h / |h| is exactly the direction each block's norm sees
(up to its gain). For every block input h_l (l = 0: the embedding; l = L: the final stream, before the final norm), per
sequence, over positions 1..T-1 (position 0, the attention sink, is reported apart):
  cos_mean     mean pairwise cosine <theta_i, theta_j>, i != j
  var          1 - |mean theta|^2 (Karagodin et al.)
  n_eff        effective number of clusters T^2 / sum_ij <theta_i, theta_j>^2 (1 for one cluster, K for K equal
               orthogonal clusters, T for orthogonal tokens)
  frac_09      share of pairs with cosine above 0.9 (the "mass at 1")
  hist         histogram of the pairwise cosines on 50 bins of [-1, 1]
  r_mean       mean token norm |h_i| / sqrt(W) (the RMS the norm divides by); r_cv its coefficient of variation
  sink_cos     mean cosine between position 0 and the other positions
Statistics are computed as the trace is written, so no layer's activations are kept (depth 1024 fits on a laptop).

  PYTHONPATH=. .venv/bin/python cluster/clustering_probe.py --out results/clustering/clustering.json \
      --data data/fineweb_2b_gpt2_32k RUN_DIR [...] [--init] [--fresh-depths 128 256] [--device mps]
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from cluster.collapse_probe import build_sets, fresh_model, load_model, run_config

SETS = ("val", "rare_natural", "unseen_iid", "rare_iid")
EDGES = torch.linspace(-1, 1, 51)


def stats(h: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-sequence clustering statistics of one layer's stream h: (B, T, W)."""
    h = h.float()
    norm = h.norm(dim=-1)  # (B, T)
    th = h / norm[..., None].clamp_min(1e-30)
    sink = th[:, 0]
    th = th[:, 1:]
    B, T, _ = th.shape
    G = th @ th.transpose(1, 2)  # (B, T, T)
    off = ~torch.eye(T, dtype=torch.bool, device=h.device)
    pairs = G[:, off]  # (B, T(T-1))
    hist = torch.stack([torch.histc(p.cpu(), bins=50, min=-1, max=1) for p in pairs]) / pairs.shape[1]
    r = norm[:, 1:] / h.shape[-1] ** 0.5
    return {
        "cos_mean": pairs.mean(1).cpu(),
        "var": (1 - th.mean(1).pow(2).sum(-1)).cpu(),
        "n_eff": (T * T / G.pow(2).sum((1, 2))).cpu(),
        "frac_09": (pairs > 0.9).float().mean(1).cpu(),
        "hist": hist,
        "r_mean": r.mean(1).cpu(),
        "r_cv": (r.std(1) / r.mean(1)).cpu(),
        "sink_cos": (th @ sink[:, :, None]).squeeze(-1).mean(1).cpu(),
    }


class StatTrace(dict):
    """A trace that turns every residual-stream record into statistics on the fly and keeps nothing else."""

    def __init__(self):
        super().__init__()
        self.layers: dict[int, dict] = {}

    def __setitem__(self, key, value):
        if key.endswith(".resid_in"):
            self.layers[int(key[5:].split(".")[0])] = stats(value)
        elif key == "resid_final":
            self.layers[-1] = stats(value)


@torch.no_grad()
def probe(model, sets: dict, device: str, batch: int, sets_wanted: tuple) -> dict:
    out = {}
    for name in sets_wanted:
        if name not in sets:
            continue
        x = sets[name]
        acc: dict[int, dict[str, list]] = {}
        for i in range(0, len(x), batch):
            tr = StatTrace()
            model(x[i:i + batch].to(device), trace=tr)
            for l, st in tr.layers.items():
                for k, v in st.items():
                    acc.setdefault(l, {}).setdefault(k, []).append(v)
        order = sorted(k for k in acc if k >= 0) + [-1]  # block inputs 0..L-1, then the final stream (layer L)
        res = {}
        for k in acc[0]:
            vals = [torch.cat(acc[l][k]) for l in order]
            res[k] = [v.mean(0).tolist() if k == "hist" else float(v.mean()) for v in vals]
            if k != "hist":
                res[k + "_sd"] = [float(v.std()) for v in vals]
        out[name] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--scan", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--init", action="store_true", help="also probe each run's initial weights")
    ap.add_argument("--no-final", action="store_true", help="probe only the initial weights")
    ap.add_argument("--fresh-depths", type=int, nargs="*", default=[],
                    help="fresh networks of the first run's configuration at these depths (initialization only)")
    ap.add_argument("--fresh-from", type=Path, help="run whose configuration the fresh networks use (default: first)")
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ref = args.fresh_from or args.runs[0]
    vocab = run_config(ref).model.vocab_size
    sets, extra = build_sets(args.data, args.n, args.T, args.scan, args.seed, vocab)
    data_meta = {"n": args.n, "T": args.T, "seed": args.seed, "sets": list(args.sets), "data": str(args.data)}
    result = {"data": data_meta, "runs": {}}
    if args.out.exists():
        old = json.loads(args.out.read_text())
        if old.get("data") == data_meta:
            result = old

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result))

    def record(key, model, cfg, meta):
        res = probe(model, sets, args.device, args.batch, tuple(args.sets))
        res["meta"] = {"depth": cfg.model.depth, "alpha": cfg.param.alpha, "lr": cfg.optim.lr,
                       "seed": cfg.train.seed, **meta}
        result["runs"][key] = res
        v = res.get("val", next(iter(v for k, v in res.items() if k != "meta")))
        print(f"{key:36s} cos {v['cos_mean'][0]:.2f} -> {v['cos_mean'][-1]:.2f}  var {v['var'][0]:.2f} -> "
              f"{v['var'][-1]:.3f}  n_eff {v['n_eff'][0]:.1f} -> {v['n_eff'][-1]:.1f}  r {v['r_mean'][0]:.2f} -> "
              f"{v['r_mean'][-1]:.2f}", flush=True)
        save()

    def free(model):
        del model
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()

    for run in args.runs:
        for which in (["init"] if args.init else []) + ([] if args.no_final else ["final"]):
            model, cfg = load_model(run, which, args.device)
            record(f"{run.name}:{which}", model, cfg, {"run": run.name, "which": which})
            free(model)
    for depth in args.fresh_depths:
        model, cfg = fresh_model(ref, depth, args.device)
        record(f"fresh_a{cfg.param.alpha:g}_L{depth}:init", model, cfg, {"run": ref.name, "which": "init", "fresh": True})
        free(model)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
