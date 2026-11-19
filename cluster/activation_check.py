"""Activation scales of trained networks, module by module (CPU, next to the checkpoints): is one part of the network
out of scale, and does that change with depth, width or LR?

  # on the cluster (CPU job, see cluster/sbatch/activation_check.sbatch): one chunk of a stage, resumable
  .venv/bin/python cluster/activation_check.py --stage stage_a --chunk 0 --chunks 10
  # one run directory
  .venv/bin/python cluster/activation_check.py --run-dir runs/x --out /tmp/act
  # on the laptop, after fetching the JSONs: tables against depth, width and LR
  .venv/bin/python cluster/activation_check.py --summarize

For the trained network and its own initialization, on 8 fixed validation windows of 256 tokens (forward only):
  embedding  RMS of the embedding output; row norms of the embedding and readout matrices (median, max, max/median);
  stream     at each block input and into the final norm: RMS; max |coordinate| / RMS (massive activations);
             share of the energy in the largest channel and in the top 1% of channels (outlier features);
             RMS of the first position / median position RMS (massive first-token activations);
             embedding RMS / stream RMS (how much of the stream the embedding still is);
  branches   per block, RMS and max/RMS of the attention and MLP branch outputs after the residual multiplier;
  attention  per block (2 windows): largest attention logit, mean attention entropy, mass on the first position;
  output     final-norm gain (mean, max), final-norm output RMS, logits RMS and max |logit|, mean log Z
             (logsumexp of the logits, what z-loss penalises), mean predictive entropy, loss.
Output: results/seed_transfer/activation_check/<stage>/<run>.json (a few KB each).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
from depthlab.data import fixed_windows  # noqa: E402
from theory_checks import load_run, stage_runs, write_json  # noqa: E402

OUT = ROOT / "results" / "seed_transfer" / "activation_check"


def rms(t):
    return float(t.double().pow(2).mean().sqrt())


def stream_stats(h, emb_rms):
    h = h.double()
    r = h.pow(2).mean().sqrt()
    ch = h.pow(2).mean(dim=(0, 1))  # energy per channel
    top = torch.sort(ch, descending=True).values
    k = max(1, len(top) // 100)
    pos = h.pow(2).mean(dim=(0, 2)).sqrt()  # RMS per position
    return {"rms": float(r), "maxabs_over_rms": float(h.abs().max() / r), "top1_channel_share": float(top[0] / ch.sum()),
            "top1pct_channel_share": float(top[:k].sum() / ch.sum()),
            "first_pos_over_median": float(pos[0] / pos.median()), "emb_over_stream": emb_rms / float(r)}


def row_norms(w):
    n = w.detach().double().norm(dim=1)
    return {"median": float(n.median()), "max": float(n.max()), "max_over_median": float(n.max() / n.median())}


@torch.no_grad()
def attention_stats(model, tr, i, nseq=2):
    att = model.blocks[i].attn
    q, k = tr[f"block{i}.attn.q"][:nseq], tr[f"block{i}.attn.k"][:nseq]
    B, T, W = q.shape
    q, k = (t.reshape(B, T, att.n_heads, att.head_dim).transpose(1, 2) for t in (q, k))
    if hasattr(att, "q_norm"):
        q, k = att.q_norm(q), att.k_norm(k)
    q, k = att.rotary(q), att.rotary(k)
    s = (q.double() @ k.double().transpose(-1, -2)) * att.scale
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    s_masked = s.masked_fill(~mask, -math.inf)
    p = s_masked.softmax(-1)
    ent = -(p * p.clamp_min(1e-300).log()).sum(-1)
    return {"max_logit": float(s.masked_fill(~mask, -math.inf).max()), "entropy": float(ent[..., 1:].mean()),
            "first_pos_mass": float(p[..., 1:, 0].mean())}


@torch.no_grad()
def network_stats(model, x, y):
    tr = {}
    logits = model(x, tr)
    n = len(model.blocks)
    emb = tr["block0.resid_in"]
    er = rms(emb)
    out = {"embedding_out_rms": er,
           "stream": [stream_stats(tr[f"block{i}.resid_in"], er) for i in range(n)] + [stream_stats(tr["resid_final"], er)],
           "attn_branch": [{"rms": rms(tr[f"block{i}.attn_branch_scaled"]),
                            "maxabs_over_rms": float(tr[f"block{i}.attn_branch_scaled"].abs().max()
                                                     / tr[f"block{i}.attn_branch_scaled"].double().pow(2).mean().sqrt())}
                           for i in range(n)],
           "mlp_branch": [{"rms": rms(tr[f"block{i}.mlp_branch_scaled"]),
                           "maxabs_over_rms": float(tr[f"block{i}.mlp_branch_scaled"].abs().max()
                                                    / tr[f"block{i}.mlp_branch_scaled"].double().pow(2).mean().sqrt())}
                          for i in range(n)],
           "attention": [attention_stats(model, tr, i) for i in range(n)]}
    lg = logits.double()
    lz = lg.logsumexp(-1)
    lp = lg.log_softmax(-1)
    g = model.final_norm.weight.detach().double()
    out["output"] = {"final_norm_gain_mean": float(g.mean()), "final_norm_gain_max": float(g.abs().max()),
                     "final_norm_out_rms": rms(tr["final_norm_out"]), "logits_rms": rms(lg),
                     "logits_maxabs": float(lg.abs().max()), "logZ_mean": float(lz.mean()),
                     "logZ_sq_mean": float(lz.pow(2).mean()), "entropy": float(-(lp.exp() * lp).sum(-1).mean()),
                     "loss": float(F.cross_entropy(lg.flatten(0, 1), y.flatten()))}
    out["embedding_rows"] = row_norms(model.embedding.weight)
    out["readout_rows"] = row_norms(model.readout.weight)
    return out


def check_run(run_dir, args):
    t0 = time.time()
    cfg, scaling, m0, mT, _ = load_run(run_dir)
    x, y, _ = fixed_windows(cfg.data.manifest, "val", args.probe_seqs, args.probe_len)
    return {"shape": {"width": cfg.model.width, "depth": cfg.model.depth, "head_dim": cfg.model.head_dim},
            "param": {"preset": cfg.param.preset, "alpha": cfg.param.alpha, "base_depth": cfg.param.base_depth},
            "lr": cfg.optim.lr, "seed": cfg.train.seed, "multiplier": scaling.residual_multiplier,
            "init": network_stats(m0, x, y), "end": network_stats(mT, x, y), "seconds": time.time() - t0}


def summarize():
    """Seed means per (stage family, width, depth, alpha, LR multiplier) of the headline quantities, init and end."""
    rows = defaultdict(list)
    for f in glob.glob(str(OUT / "*" / "*.json")):
        d = json.loads(Path(f).read_text())
        L = d["shape"]["depth"]
        a = "any" if L == d["param"]["base_depth"] else d["param"]["alpha"]
        rows[(d["shape"]["width"], L, a, round(d["lr"] / 4e-3, 2))].append(d)

    def head(s):
        st = s["stream"]
        return [s["embedding_out_rms"], st[1]["rms"] if len(st) > 2 else math.nan, st[-1]["rms"],
                max(x["maxabs_over_rms"] for x in st), max(x["top1_channel_share"] for x in st),
                max(x["first_pos_over_median"] for x in st), st[-1]["emb_over_stream"],
                max(x["max_logit"] for x in s["attention"]), s["output"]["logits_rms"], s["output"]["logits_maxabs"],
                s["output"]["logZ_mean"], s["output"]["final_norm_gain_max"], s["readout_rows"]["max_over_median"],
                s["embedding_rows"]["max_over_median"], s["output"]["loss"]]

    cols = ["emb", "h_blk1", "h_final", "max/rms", "top1ch", "pos0/med", "emb/h_fin", "attn_max", "logit_rms",
            "logit_max", "logZ", "gain_max", "ro_row_mx/md", "emb_row_mx/md", "loss"]
    print(f"{'W':>4} {'L':>3} {'a':>4} {'lr':>5} {'n':>2} " + " ".join(f"{c:>12}" for c in cols))
    table = []
    for k in sorted(rows, key=lambda k: (k[0], k[1], str(k[2]), k[3])):
        v = rows[k]
        for when in ("init", "end"):
            m = np.mean([head(d[when]) for d in v], axis=0)
            table.append({"width": k[0], "depth": k[1], "alpha": k[2], "lr_mult": k[3], "n": len(v), "when": when,
                          **dict(zip(cols, map(float, m)))})
            if when == "end" or k[3] == 1.0:
                print(f"{k[0]:4d} {k[1]:3d} {str(k[2]):>4} {k[3]:5} {len(v):2d} " + " ".join(f"{x:12.4g}" for x in m)
                      + ("  (init)" if when == "init" else ""))
    (OUT / "summary.json").write_text(json.dumps(table, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--chunks", type=int, default=1)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--probe-seqs", type=int, default=8)
    p.add_argument("--probe-len", type=int, default=256)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        return summarize()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.run_dir:
        out_dir, runs = args.out or OUT / "single", [(args.run_dir.name, args.run_dir)]
    elif args.stage:
        out_dir, runs = args.out or OUT / args.stage, stage_runs(args.stage, False)[args.chunk :: args.chunks]
    else:
        p.error("give --stage, --run-dir or --summarize")
    done = failed = 0
    for name, run_dir in runs:
        path = out_dir / f"{name}.json"
        if path.exists():
            continue
        try:
            res = check_run(run_dir, args)
        except Exception as exc:  # one bad run must not stop the chunk
            failed += 1
            print(f"FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        res["name"] = name
        write_json(path, res)
        done += 1
        print(f"{name}: {res['seconds']:.1f} s  loss {res['end']['output']['loss']:.3f}  final stream "
              f"{res['end']['stream'][-1]['rms']:.1f}  max/rms {max(s['maxabs_over_rms'] for s in res['end']['stream']):.0f}",
              flush=True)
    print(f"chunk {args.chunk}/{args.chunks}: {done} written, {failed} failed, {len(runs)} in chunk", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
