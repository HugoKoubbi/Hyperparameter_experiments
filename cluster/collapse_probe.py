"""Does a network collapse on inputs it has (almost) never seen? Init against trained, in-distribution against rare.

At initialization, and during the first steps of training, the residual stream of every position becomes one common
vector and the prediction falls back to the unigram distribution (results/seed_transfer/plateau_probe). This probe asks
whether a TRAINED network does the same on inputs far from its training distribution, and how that depends on depth
and alpha. It runs forward passes only (CPU or MPS), on the weights of finished runs.

Input sets (T tokens each, from the validation split of the run's corpus; token frequencies counted on that split):
  val            random validation windows (in distribution)
  rare_natural   the validation windows with the lowest mean log unigram frequency among `--scan` random windows
                 (real FineWeb text made of rare tokens: code, numbers, other languages, markup)
  rare_iid       i.i.d. tokens drawn uniformly from the rarest decile of the tokens that occur at least once
  unseen_iid     i.i.d. tokens that never occur in the split (only if there are enough of them)
  unigram_iid    i.i.d. tokens from the unigram distribution (frequent tokens, no structure): separates "no
                 structure" from "rare"
  repeat_rare    one rare token repeated T times (one token per sequence)

Per model and set (positions 1..T-1): next-token entropy, KL(prediction || unigram), cross-entropy on the next token,
the share of top-10 unigram tokens among the argmax predictions, and, at every residual-stream depth, the common-mode
share |mean_t h_t|^2 / mean_t |h_t|^2 (1 = every position carries the same vector) and the participation-ratio rank of
the centred stream divided by T. With --pairwise, the runs are loaded together (e.g. seeds of one configuration) and
the mean symmetric KL between their predictions is reported per set: do seeds agree on familiar inputs and disagree on
rare ones?

  PYTHONPATH=. .venv/bin/python cluster/collapse_probe.py --out results/collapse_probe/probe.json \
      --data data/fineweb_2b_gpt2_32k RUN_DIR [RUN_DIR ...] [--init] [--pairwise] [--device mps]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from depthlab.config import from_dict, validate
from depthlab.model import build_model
from dataclasses import replace

from depthlab.parameterization import init_parameters, scaling_for
from depthlab.init_state import load_init  # noqa: E402

SETS = ("val", "rare_natural", "rare_iid", "unseen_iid", "unigram_iid", "repeat_rare")


def run_config(run_dir: Path):
    raw = json.loads((run_dir / "config.json").read_text())
    return from_dict(raw.get("config", raw))  # a run's config.json wraps the config with its hash and overrides


def load_model(run_dir: Path, which: str, device: str):
    """`which` = 'final' (latest full checkpoint) or 'init' (snapshots/init)."""
    cfg = run_config(run_dir)
    validate(cfg)
    if which == "init":
        payload = load_init(run_dir)  # the snapshot, or rebuilt from config + seed (depthlab.init_state)
    else:
        pointer = json.loads((run_dir / "latest.json").read_text())
        payload = torch.load(run_dir / pointer["path"] / "state.pt", map_location="cpu", weights_only=False)
    model = build_model(cfg.model, scaling_for(cfg))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), cfg


def build_sets(data: Path, n: int, T: int, scan: int, seed: int, vocab: int) -> tuple[dict, dict]:
    val = np.memmap(data / "val.bin", dtype=np.uint16, mode="r")
    counts = np.bincount(np.asarray(val), minlength=vocab).astype(np.float64)
    unigram = (counts + 0.5) / (counts.sum() + 0.5 * vocab)
    logu = np.log(unigram)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(val) - T - 1, size=scan)
    windows = np.stack([np.asarray(val[s:s + T]) for s in starts]).astype(np.int64)
    score = logu[windows].mean(1)
    seen = np.flatnonzero(counts > 0)
    seen = seen[seen != vocab - 1]
    rare = seen[counts[seen] <= np.quantile(counts[seen], 0.1)]
    unseen = np.flatnonzero(counts == 0)
    sets = {
        "val": windows[:n],
        "rare_natural": windows[np.argsort(score)[:n]],
        "rare_iid": rng.choice(rare, size=(n, T)),
        "unigram_iid": rng.choice(vocab, size=(n, T), p=unigram / unigram.sum()),
        "repeat_rare": np.repeat(rng.choice(rare, size=(n, 1)), T, axis=1),
    }
    if len(unseen) >= 20:
        sets["unseen_iid"] = rng.choice(unseen, size=(n, T))
    pct = np.argsort(np.argsort(counts)) / vocab  # frequency percentile of each token id
    info = {"val_tokens": int(counts.sum()), "unigram_entropy": float(-(unigram * logu).sum()),
            "n_seen": int(len(seen)), "n_unseen": int(len(unseen)), "rare_decile_max_count": float(counts[rare].max()),
            "set_mean_freq_percentile": {k: float(pct[v].mean()) for k, v in sets.items()},
            "rare_natural_mean_log_unigram": float(score[np.argsort(score)[:n]].mean()),
            "val_mean_log_unigram": float(score[:n].mean())}
    return {k: torch.from_numpy(v) for k, v in sets.items()}, {"info": info, "logu": torch.from_numpy(logu).float()}


class KeepTrace(dict):
    """A trace that keeps only the residual stream (a deep model's full trace would not fit in memory)."""
    def __setitem__(self, key, value):
        if key.endswith(".resid_in") or key in ("resid_final", "final_norm_out"):
            super().__setitem__(key, value)


def fresh_model(run_dir: Path, depth: int, device: str):
    """A freshly initialized network of the run's configuration at another depth (same seed, same init rules)."""
    cfg = run_config(run_dir)
    cfg = replace(cfg, model=replace(cfg.model, depth=depth))
    validate(cfg)
    torch.manual_seed(cfg.train.seed)
    scaling = scaling_for(cfg)
    model = build_model(cfg.model, scaling)
    with torch.no_grad():
        init_parameters(model, scaling)
    return model.to(device).eval(), cfg


def share(h: torch.Tensor) -> torch.Tensor:
    """Per sequence: |mean over positions|^2 / mean |h_t|^2. h: (B, T, W)."""
    m = h.mean(1)
    return m.pow(2).sum(-1) / h.pow(2).sum(-1).mean(1)


def pr_rank(h: torch.Tensor) -> torch.Tensor:
    """Per sequence: participation ratio of the centred stream's singular values, divided by T."""
    c = h - h.mean(1, keepdim=True)
    s = torch.linalg.svdvals(c.float().cpu()) ** 2
    return (s.sum(-1) ** 2 / (s.pow(2).sum(-1) + 1e-30)) / h.shape[1]


@torch.no_grad()
def probe_model(model, sets: dict, logu: torch.Tensor, device: str, batch: int) -> dict:
    out = {}
    top10 = torch.topk(logu, 10).indices
    lu = logu.to(device)
    for name, x in sets.items():
        acc = {k: [] for k in ("entropy", "kl_unigram", "ce", "top10_argmax", "distinct_argmax")}
        ent_pos, kl_pos = [], []  # per position, summed over sequences
        layers_share, layers_rank = [], []
        for i in range(0, len(x), batch):
            xb = x[i:i + batch].to(device)
            tr = KeepTrace()
            logits = model(xb, trace=tr).float()
            lp = torch.log_softmax(logits[:, :-1], -1)
            p = lp.exp()
            ent = -(p * lp).sum(-1)
            kl = (p * (lp - lu)).sum(-1)
            acc["entropy"].append(ent.mean(1).cpu())
            acc["kl_unigram"].append(kl.mean(1).cpu())
            ent_pos.append(ent.sum(0).cpu())
            kl_pos.append(kl.sum(0).cpu())
            acc["ce"].append(-lp.gather(-1, xb[:, 1:, None]).squeeze(-1).mean(1).cpu())
            am = lp.argmax(-1).cpu()
            acc["top10_argmax"].append(torch.isin(am, top10).float().mean(1))
            acc["distinct_argmax"].append(torch.tensor([len(torch.unique(r)) / r.numel() for r in am]))
            keys = sorted((k for k in tr if k.endswith(".resid_in")), key=lambda k: int(k[5:].split(".")[0]))
            hs = [tr[k] for k in keys] + [tr["resid_final"], tr["final_norm_out"]]
            layers_share.append(torch.stack([share(h.float()).cpu() for h in hs], 1))
            layers_rank.append(torch.stack([pr_rank(h) for h in hs], 1))
        res = {k: float(torch.cat(v).mean()) for k, v in acc.items()}
        res["entropy_by_position"] = (torch.stack(ent_pos).sum(0) / len(x)).tolist()  # positions 0..T-2
        res["kl_unigram_by_position"] = (torch.stack(kl_pos).sum(0) / len(x)).tolist()
        sh, rk = torch.cat(layers_share), torch.cat(layers_rank)
        res["common_share_by_depth"] = sh.mean(0).tolist()  # embedding output, after each block, final norm output
        res["pr_rank_by_depth"] = rk.mean(0).tolist()
        res["common_share_final"] = float(sh[:, -2].mean())
        res["pr_rank_final"] = float(rk[:, -2].mean())
        out[name] = res
    return out


@torch.no_grad()
def pairwise(models: list, sets: dict, device: str, batch: int) -> dict:
    """Mean symmetric KL between the predictions of every pair of models, per set."""
    out = {}
    for name, x in sets.items():
        tot, cnt = torch.zeros(len(models), len(models)), 0
        for i in range(0, len(x), batch):
            xb = x[i:i + batch].to(device)
            lps = [torch.log_softmax(m(xb).float()[:, :-1], -1) for m in models]
            for a, b in itertools.combinations(range(len(models)), 2):
                pa, pb = lps[a].exp(), lps[b].exp()
                skl = 0.5 * ((pa * (lps[a] - lps[b])).sum(-1) + (pb * (lps[b] - lps[a])).sum(-1))
                tot[a, b] += float(skl.sum().cpu())
            cnt += xb.shape[0] * (xb.shape[1] - 1)
        pairs = [float(tot[a, b] / cnt) for a, b in itertools.combinations(range(len(models)), 2)]
        out[name] = {"mean_sym_kl": float(np.mean(pairs)), "pairs": pairs}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="dataset folder with val.bin (the runs' corpus)")
    ap.add_argument("--n", type=int, default=32, help="sequences per set")
    ap.add_argument("--T", type=int, default=256, help="tokens per sequence")
    ap.add_argument("--scan", type=int, default=20000, help="random validation windows scanned for rare_natural")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--init", action="store_true", help="also probe each run's initial weights")
    ap.add_argument("--pairwise", action="store_true", help="symmetric KL between the runs' final predictions")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fresh-depths", type=int, nargs="*", default=[],
                    help="also probe freshly initialized networks of the first run's configuration at these depths")
    ap.add_argument("--fresh-only", action="store_true", help="probe only the fresh networks, not the runs")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    vocab = run_config(args.runs[0]).model.vocab_size
    sets, extra = build_sets(args.data, args.n, args.T, args.scan, args.seed, vocab)
    result = {"settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                           if k not in ("runs",)},
              "data": extra["info"], "runs": {}}
    if args.out.exists():  # accumulate across invocations (one run at a time keeps memory low)
        old = json.loads(args.out.read_text())
        if old.get("data") == result["data"]:
            result["runs"] = old.get("runs", {})
            result.update({k: v for k, v in old.items() if k.startswith("pairwise")})
    def save() -> None:  # after every model, so a crash keeps what was measured
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")

    def free() -> None:
        import gc
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()

    for run in ([] if args.fresh_only else args.runs):
        for which in (("init", "final") if args.init else ("final",)):
            model, cfg = load_model(run, which, args.device)
            res = probe_model(model, sets, extra["logu"], args.device, args.batch)
            res["meta"] = {"depth": cfg.model.depth, "alpha": cfg.param.alpha, "lr": cfg.optim.lr,
                           "seed": cfg.train.seed, "which": which}
            result["runs"][f"{run.name}:{which}"] = res
            print(f"{run.name:28s} {which:5s} " + "  ".join(
                f"{s}: H {r['entropy']:.2f} KLu {r['kl_unigram']:.2f} share {r['common_share_final']:.2f}"
                for s, r in res.items() if s in ("val", "rare_natural", "rare_iid", "repeat_rare")), flush=True)
            del model
            free()
            save()
    for depth in args.fresh_depths:
        model, cfg = fresh_model(args.runs[0], depth, args.device)
        res = probe_model(model, sets, extra["logu"], args.device, args.batch)
        res["meta"] = {"depth": depth, "alpha": cfg.param.alpha, "lr": cfg.optim.lr, "seed": cfg.train.seed,
                       "which": "init", "fresh": True}
        result["runs"][f"fresh_a{cfg.param.alpha:g}_L{depth}:init"] = res
        print(f"fresh alpha {cfg.param.alpha:g} L{depth:4d} init " + "  ".join(
            f"{s}: share {r['common_share_final']:.2f} rank {r['pr_rank_final']:.3f}"
            for s, r in res.items() if s in ("val", "rare_natural", "unseen_iid")), flush=True)
        del model
        free()
        save()
    if args.pairwise and len(args.runs) > 1:
        models = [load_model(r, "final", args.device)[0] for r in args.runs]
        key = "pairwise:" + ",".join(r.name for r in args.runs)
        result[key] = pairwise(models, sets, args.device, args.batch)
        print(key, {s: round(v["mean_sym_kl"], 3) for s, v in result[key].items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
