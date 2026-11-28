"""How much weight decay acts on the recipe-2 runs: shrinkage, per-step update size, displacement net of decay.

Decoupled AdamW, per tensor of a role with LR eta_k (schedule included) and decay lambda:
    W_{k+1} = (1 - eta_k lambda) W_k - eta_k U_k,      U_k = m_hat / (sqrt(v_hat) + eps)   (Adam's normalized update)
so  W_K = p_K W_0 - sum_{k<K} eta_k (prod_{k<j<K} (1 - eta_j lambda)) U_k,    p_K = prod_{k<K} (1 - eta_k lambda).
Quantities (per role: embedding, hidden matrices, readout; the norms have no decay):
  S_K      = sum_{k<K} eta_k lambda                 shrinkage exponent (p_K ~ exp(-S_K))
  p_K                                               what is left of W_0 after K steps
  step     = ||eta_k U_k||_F / ||W_0||_F            one update against the init; rms(U) = 1 gives eta_k / sigma_0
  learned  = ||W_K - p_K W_0||_F / ||W_0||_F        displacement net of the decay of W_0 (the accumulated updates)
  rel      = ||W_K - W_0||_F / ||W_0||_F            total displacement (cluster/weight_displacement.py)
Zero-parameter references (rms(U) = 1): free random walk of the updates sqrt(sum eta_k^2 keep_k^2) / sigma_0, and
fully aligned updates sum eta_k keep_k / sigma_0, with keep_k = prod_{k<j<K} (1 - eta_j lambda).

`learned` and `step` are measured on Ceremade from the checkpoints: every completed run (K = T, final weights; their
Adam moments were not kept) and every unfinished run, whose intermediate checkpoint keeps the moments, so that the
last update eta_{K-1} U_{K-1} is measured exactly. Rerunning the measurement adds the newer intermediate checkpoints
(records are keyed by run and step).

  # Ceremade, CPU (shards in parallel); the logits_code copy of depthlab has load_init
  PYTHONPATH=logits_code .venv/bin/python cluster/wd_shrinkage.py --measure --shard 0 --nshards 4
  # laptop, after fetching results/wd_shrinkage/measure_*.jsonl
  .venv/bin/python cluster/wd_shrinkage.py        # -> results/wd_shrinkage/wd_shrinkage.{json,png,pdf}
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))  # after PYTHONPATH: on Ceremade the logits_code copy of depthlab wins
sys.path.insert(0, str(ROOT / "cluster"))
OUT = ROOT / "results" / "wd_shrinkage"
RUN_GLOBS = ("runs/hp_transfer/xfer100m_w512/*", "runs/hp_transfer/batch_*/*", "runs/seed_xfer/*/*")
ROLES = ("embedding", "hidden_matrix", "readout")
HIDDEN = ("attn_q", "attn_k", "attn_v", "attn_out", "mlp_gate", "mlp_up", "mlp_down")
MODULES = (*HIDDEN, "embedding", "readout")


def load_cfg(run_dir: Path):
    from depthlab.config import from_dict, validate

    raw = json.loads((Path(run_dir) / "config.json").read_text())
    cfg = from_dict(raw.get("config", raw))
    validate(cfg)
    return cfg


def schedule(cfg, K: int | None = None) -> dict:
    """Per role: the exact decay and update-size quantities of the first K steps (K = T by default)."""
    from depthlab.optim import lr_scale
    from depthlab.parameterization import scaling_for

    T = cfg.total_steps
    K = T if K is None else K
    sc = np.array([lr_scale(t * cfg.global_batch_tokens, cfg) for t in range(T)])
    out = {"steps": T, "K": K}
    for role in ROLES:
        r = scaling_for(cfg).rules[role]
        e = cfg.optim.lr * r.lr_mult * sc[:K]
        lam = r.weight_decay
        f = 1.0 - e * lam
        keep = np.append(np.cumprod(f[::-1])[::-1][1:], 1.0)  # prod_{k<j<K} (1 - eta_j lambda)
        s0 = r.init_std
        out[role] = {"lambda": lam, "eta_peak": float(e.max()), "sigma0": s0, "S": float(e.sum() * lam),
                     "p": float(np.prod(f)), "step_peak_bound": float(e.max() / s0), "eta_last": float(e[-1]),
                     "walk": float(math.sqrt(np.sum((e * keep) ** 2)) / s0), "aligned": float(np.sum(e * keep) / s0),
                     "walk_free": float(math.sqrt(np.sum(e**2)) / s0),
                     "eta_over_lambda": float(e.max() / lam) if lam else None}
    return out


def pieces(name: str, w):
    """(module, block, tensor) pieces of one parameter: Q|K|V and gate|up rows split, as cluster/displacement_modules."""
    m = re.fullmatch(r"blocks\.(\d+)\.(attn\.w_qkv|attn\.w_out|mlp\.w_gate_up|mlp\.w_down)", name)
    if m:
        b, kind = int(m.group(1)), m.group(2)
        if kind == "attn.w_qkv":
            return list(zip(("attn_q", "attn_k", "attn_v"), (b,) * 3, w.chunk(3, dim=0)))
        if kind == "mlp.w_gate_up":
            return list(zip(("mlp_gate", "mlp_up"), (b,) * 2, w.chunk(2, dim=0)))
        return [({"attn.w_out": "attn_out", "mlp.w_down": "mlp_down"}[kind], b, w)]
    if name in ("embedding.weight", "readout.weight"):
        return [(name.split(".")[0], None, w)]
    return []


def adam_updates(payload: dict, cfg) -> dict:
    """name -> U of the last step, from the checkpoint's Adam moments ({} when they were not kept)."""
    import torch

    opt = payload.get("optimizer") or {}
    state = opt.get("state") or {}
    if not state:
        return {}
    from depthlab.parameterization import scaling_for

    b1, b2 = scaling_for(cfg).betas
    out = {}
    for g in opt["param_groups"]:
        for idx, name in zip(g["params"], g["tensor_names"]):
            s = state.get(idx)
            if s is None:
                continue
            t = float(s["step"])
            m = s["exp_avg"].double() / (1 - b1**t)
            v = s["exp_avg_sq"].double() / (1 - b2**t)
            out[name] = (m / (v.sqrt() + g["eps"])).to(torch.float64)
    return out


def measure(shard: int, nshards: int, tag: str | None = None) -> None:
    import torch

    from depthlab import checkpoint as ckpt
    from depthlab.init_state import load_init

    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"measure_{tag or shard}.jsonl"
    done = set()
    for prev in OUT.glob("measure_*.jsonl"):
        for line in prev.read_text().splitlines():
            r = json.loads(line)
            done.add((r["run_dir"], r["K"]))
    dirs = sorted({d for g in RUN_GLOBS for d in ROOT.glob(g) if (d / "config.json").exists()})
    dirs = [d for i, d in enumerate(dirs) if i % nshards == shard]
    for d in dirs:
        rel_dir = str(d.relative_to(ROOT))
        steps = sorted((int(c.name.split("_")[1]), c) for c in (d / "checkpoints").glob("step_*")
                       if (c / "state.pt").exists()) if (d / "checkpoints").exists() else []
        todo = [(K, c) for K, c in steps if K > 0 and (rel_dir, K) not in done]
        if not todo:
            continue
        try:
            cfg = load_cfg(d)
            w0 = load_init(d)["model"]
        except Exception as exc:  # a config of an older schema
            print(f"skip {rel_dir}: {exc!r}", flush=True)
            continue
        for K, cdir in todo:
            try:
                wk_payload = ckpt.load(cdir, "full")
            except Exception as exc:  # a checkpoint deleted or replaced while read
                print(f"skip {rel_dir} step {K}: {exc!r}", flush=True)
                continue
            if int(wk_payload["step"]) != K:
                continue
            _record(path, d, rel_dir, cfg, w0, wk_payload, K)


def _record(path: Path, d: Path, rel_dir: str, cfg, w0: dict, wk_payload: dict, K: int) -> None:
    from depthlab.parameterization import role_of, scaling_for

    sch = schedule(cfg, K)
    upd = adam_updates(wk_payload, cfg)
    wk = wk_payload["model"]
    acc, prof = {}, {}
    for name, a in w0.items():
        role = role_of(name)
        if role not in ROLES:
            continue
        p, eta = sch[role]["p"], sch[role]["eta_last"]
        u_all = upd.get(name)
        u_pieces = pieces(name, u_all) if u_all is not None else None
        for i, (mod, b, a_) in enumerate(pieces(name, a)):
            t_ = pieces(name, wk[name])[i][2]
            a_, t_ = a_.double(), t_.double()
            s = {"i2": float(a_.pow(2).sum()), "d2": float((t_ - a_).pow(2).sum()),
                 "l2": float((t_ - p * a_).pow(2).sum()), "t2": float(t_.pow(2).sum()), "n": a_.numel()}
            if u_pieces is not None:
                u = u_pieces[i][2]
                s["u2"] = float(u.pow(2).sum())
                s["eu2"] = eta**2 * s["u2"]
            for k, v in s.items():
                acc.setdefault(mod, {}).setdefault(k, 0.0)
                acc[mod][k] += v
            if b is not None:
                prof.setdefault(mod, {})[b] = math.sqrt(s["l2"] / s["i2"])
    hid = {k: sum(acc[m].get(k, 0.0) for m in HIDDEN if m in acc) for k in acc[HIDDEN[0]]}
    acc["hidden"] = hid
    mods = {}
    for m, s in acc.items():
        mods[m] = {"rel": math.sqrt(s["d2"] / s["i2"]), "learned": math.sqrt(s["l2"] / s["i2"]),
                   "norm": math.sqrt(s["t2"] / s["i2"]), "w0_rms": math.sqrt(s["i2"] / s["n"])}
        if "u2" in s:
            mods[m]["u_rms"] = math.sqrt(s["u2"] / s["n"])
            mods[m]["step"] = math.sqrt(s["eu2"] / s["i2"])
        if m in prof:
            mods[m]["learned_profile"] = [prof[m][b] for b in sorted(prof[m])]
    rec = {"run_dir": rel_dir, "name": d.name, "stage": d.parent.name, "K": K, "T": cfg.total_steps,
           "completed": K == cfg.total_steps, "alpha": cfg.param.alpha, "depth": cfg.model.depth,
           "width": cfg.model.width, "seed": cfg.train.seed, "lr": cfg.optim.lr,
           "wd_rule": cfg.param.depth_weight_decay, "wd": cfg.optim.weight_decay,
           "precision": cfg.train.precision, "batch_tokens": cfg.global_batch_tokens,
           "beta1": scaling_for(cfg).betas[0], "has_moments": bool(upd), "schedule": sch, "modules": mods}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    h = mods["hidden"]
    print(f"{rel_dir} K={K} S_h={sch['hidden_matrix']['S']:.3f} p_h={sch['hidden_matrix']['p']:.3f} "
          f"rel={h['rel']:.3f} learned={h['learned']:.3f}" + (f" step={h['step']:.2e}" if "step" in h else ""),
          flush=True)


def analytic(alpha: float, depth: int, eta: float = 1e-2, rule: str = "relative") -> dict:
    """schedule() of the recipe-2 config (xfer100m_w512) at this point, for any depth rule of the decay."""
    import copy

    import hp_transfer as hx
    from depthlab.config import from_dict, validate

    cfg = from_dict(copy.deepcopy(hx.make_config("x", "a6000", alpha, depth, eta,
                                                 overrides={"param.depth_weight_decay": rule})))
    validate(cfg)
    return schedule(cfg)


def load_records() -> list[dict]:
    recs = {}
    for f in sorted(OUT.glob("measure_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            recs[(r["run_dir"], r["K"])] = r
    return list(recs.values())


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import hp_transfer as hx
    import transfer_style as ts

    ts.apply_rc()
    depths = hx.DEPTHS
    recs = load_records()
    fin = [r for r in recs if r["completed"] and r["stage"] == hx.STAGE and r["wd_rule"] == "relative"
           and r["seed"] == 0 and r["wd"] > 0]
    mom = [r for r in recs if r["has_moments"]]
    rules = {"relative": "-", "coupled": "--", "independent": ":"}
    u_med = float(np.median([r["modules"]["hidden"]["u_rms"] for r in mom])) if mom else None
    res = {"analytic": [], "measured_final": [], "measured_moments": []}
    for a in hx.ALPHAS:
        for rule in rules:
            for L in depths:
                s = analytic(a, L, rule=rule)
                res["analytic"].append({"alpha": a, "rule": rule, "depth": L, "eta_base": 1e-2,
                                        **{f"{role}_{k}": s[role][k] for role in ROLES
                                           for k in ("S", "p", "step_peak_bound", "walk", "aligned")}})

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    for i, a in enumerate(hx.ALPHAS):
        al = "1/2" if a == 0.5 else "1"
        col = ts.ALPHA_COLOR[a]
        an = [x for x in res["analytic"] if x["alpha"] == a]

        ax = axes[i, 0]  # shrinkage exponent S_T = sum eta lambda
        for rule, ls in rules.items():
            xs = [x for x in an if x["rule"] == rule]
            ax.plot([x["depth"] for x in xs], [x["hidden_matrix_S"] for x in xs], ls=ls, color=col, lw=1.4,
                    marker="o" if rule == "relative" else None, ms=3, label=f"hidden, {rule}")
        xs = [x for x in an if x["rule"] == "relative"]
        ax.plot([x["depth"] for x in xs], [x["embedding_S"] for x in xs], color=ts.MUTED, lw=1.2, marker="s", ms=3,
                label="embedding / readout (= hidden, independent, at $\\alpha=1/2$)")
        ax.axhline(1, color=ts.MUTED, lw=0.6, ls=":")
        ax.set(xscale="log", yscale="log", xlabel="depth $L$",
               ylabel=r"$S_T=\sum_{k<T}\eta_{L,k}\lambda_{L,k}$",
               title=rf"Shrinkage at $\eta_{{base}}=10^{{-2}}$, $\alpha={al}$", ylim=(0.03, 4))
        sec = ax.secondary_yaxis("right", functions=(lambda s: np.exp(-np.asarray(s)),
                                                     lambda p: -np.log(np.clip(p, 1e-300, None))))
        sec.set_ylabel(r"$p_T=\prod_k(1-\eta_k\lambda_k)$")
        ax.legend(fontsize=6.5)

        ax = axes[i, 1]  # one step against the init
        ax.plot([x["depth"] for x in xs], [x["hidden_matrix_step_peak_bound"] for x in xs], color=col, lw=1.4,
                marker="o", ms=3, label=r"hidden, $\eta_{peak}/\sigma_0$ (rms$\,U=1$)")
        ax.plot([x["depth"] for x in xs], [x["embedding_step_peak_bound"] for x in xs], color=ts.MUTED, lw=1.2,
                marker="s", ms=3, label=r"embedding, $\eta_{peak}/\sigma_0$")
        if u_med:
            ax.plot([x["depth"] for x in xs], [u_med * x["hidden_matrix_step_peak_bound"] for x in xs], color=col,
                    lw=1.0, ls="--", label=rf"hidden, measured rms$\,U={u_med:.2f}$")
        for r in mom:
            if r["alpha"] != a and r["depth"] != 2:
                continue
            h = r["modules"]["hidden"]
            sh = r["schedule"]["hidden_matrix"]
            est = h["u_rms"] * sh["eta_peak"] / h["w0_rms"] * 1e-2 / r["lr"]  # peak step, rescaled to eta_base 1e-2
            ax.scatter(r["depth"], est, s=12, color=col, edgecolor="k", lw=0.4, zorder=3)
            res["measured_moments"].append({"run": r["name"], "K": r["K"], "alpha": a, "depth": r["depth"],
                                            "lr": r["lr"], "u_rms_hidden": h["u_rms"], "step_hidden": h["step"],
                                            "u_rms_embedding": r["modules"]["embedding"]["u_rms"],
                                            "u_rms_readout": r["modules"]["readout"]["u_rms"]})
        ax.set(xscale="log", yscale="log", xlabel="depth $L$",
               ylabel=r"$\|\eta_{L,k}U_{L,k}\|_F/\|W_{L,0}\|_F$ at peak LR",
               title=rf"One Adam step against the init, $\alpha={al}$", ylim=(0.01, 1))
        ax.legend(fontsize=6.5, title="points: measured rms$\\,U$ at a checkpoint" if mom else None,
                  title_fontsize=6)

        ax = axes[i, 2]  # learned part vs total displacement
        by_depth = {}
        for r in fin:
            if abs(r["lr"] - 1e-2) > 1e-12 or not (r["alpha"] == a or r["depth"] == 2):
                continue
            gpu = r["name"].split("_")[0]
            if r["depth"] in hx.PRIMARY and gpu != hx.PRIMARY[r["depth"]] and r["depth"] in by_depth:
                continue
            by_depth[r["depth"]] = r
        Ls = sorted(by_depth)
        if Ls:
            for k, lab, ls, mk in (("learned", r"$\|W_T-p_TW_0\|/\|W_0\|$", "-", "o"),
                                   ("rel", r"$\|W_T-W_0\|/\|W_0\|$", "--", "^")):
                ax.plot(Ls, [by_depth[L]["modules"]["hidden"][k] for L in Ls], ls=ls, marker=mk, ms=3.5, color=col,
                        label=f"hidden, {lab}")
            ax.plot(Ls, [by_depth[L]["modules"]["embedding"]["learned"] for L in Ls], color=ts.MUTED, marker="s",
                    ms=3, label="embedding, learned")
            ax.plot(Ls, [by_depth[L]["schedule"]["hidden_matrix"]["walk"] for L in Ls], color=col, lw=0.9, ls=":",
                    label=r"walk model $\sqrt{\sum\eta_k^2\,keep_k^2}/\sigma_0$")
            ax.plot(Ls, [by_depth[L]["schedule"]["hidden_matrix"]["p"] for L in Ls], color=ts.MUTED, lw=0.9,
                    ls="-.", label=r"$p_T$ (decayed init)")
            for L in Ls:
                r = by_depth[L]
                res["measured_final"].append({"run": r["name"], "alpha": a, "depth": L, "lr": r["lr"],
                                              **{f"{m}_{k}": r["modules"][m][k] for m in ("hidden", "embedding", "readout")
                                                 for k in ("rel", "learned", "norm")},
                                              "hidden_S": r["schedule"]["hidden_matrix"]["S"],
                                              "hidden_p": r["schedule"]["hidden_matrix"]["p"],
                                              "hidden_walk": r["schedule"]["hidden_matrix"]["walk"]})
        ax.set(xscale="log", yscale="log", xlabel="depth $L$", ylabel="relative to $\\|W_0\\|_F$",
               title=rf"Displacement net of decay, $\eta_{{base}}=10^{{-2}}$, $\alpha={al}$")
        ax.legend(fontsize=6)
    for ax in axes.flat:
        ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"wd_shrinkage.{ext}")
    res["collapse"] = collapse_figure(recs, plt, ts, hx)
    res["u_rms_median_hidden"] = u_med
    (OUT / "wd_shrinkage.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{len(recs)} records ({len(fin)} final seed-0 relative-rule, {len(mom)} with Adam moments)")


def decay_factor(S: float, shape: np.ndarray) -> float:
    """walk with decay / walk without, for a schedule of this shape and total sum_k eta_k lambda = S."""
    e = shape / shape.sum() * S
    keep = np.append(np.cumprod((1 - e)[::-1])[::-1][1:], 1.0)
    return float(math.sqrt(np.sum((shape * keep) ** 2) / np.sum(shape**2)))


def collapse_figure(recs, plt, ts, hx) -> dict:
    """Is the effect of decay a function of S alone? measured / free walk against S, every completed run."""
    import copy

    from depthlab.config import from_dict, validate
    from depthlab.optim import lr_scale

    cfg = from_dict(copy.deepcopy(hx.make_config("x", "a6000", 1.0, 8, 1e-2)))
    validate(cfg)
    shape = np.array([lr_scale(t * cfg.global_batch_tokens, cfg) for t in range(cfg.total_steps)])
    rows = []
    for r in recs:
        if not r["completed"]:
            continue
        sh = r["schedule"]["hidden_matrix"]
        free = sh.get("walk_free") or sh["walk"] / decay_factor(sh["S"], shape)
        rows.append({"name": r["name"], "stage": r["stage"], "alpha": r["alpha"], "depth": r["depth"],
                     "lr": r["lr"], "rule": r["wd_rule"], "wd": r["wd"], "S": sh["S"], "f": decay_factor(sh["S"], shape),
                     "measured_over_free": r["modules"]["hidden"]["learned"] / free,
                     **{f"{m}_over_walk": r["modules"][m]["learned"] / sh["walk"] for m in HIDDEN}})
    Ss = np.geomspace(1e-3, 60, 200)
    fS = np.array([decay_factor(x, shape) for x in Ss])
    thr = {f"S_at_{int(q * 100)}pct": float(np.interp(1 - q, fS[::-1], Ss[::-1])) for q in (0.05, 0.10, 0.20)}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for a in (0.5, 1.0):
        pts = [x for x in rows if x["alpha"] == a and x["S"] > 0]
        ax.scatter([x["S"] for x in pts], [x["measured_over_free"] for x in pts], s=[6 + 1.5 * x["depth"] ** 0.5 * 3 for x in pts],
                   color=ts.ALPHA_COLOR[a], alpha=0.55, lw=0, label=rf"$\alpha={'1/2' if a == 0.5 else '1'}$ (size: depth)")
    ax.plot(Ss, fS, color="k", lw=1.2, label=r"model $f(S)$, rms$\,U$ uncorrelated unit steps")
    ax.plot(Ss, 0.92 * fS, color="k", lw=0.9, ls="--", label=r"$0.92\,f(S)$ = $0.21\sqrt{19}$ (measured rms$\,U$)")
    for q, ls in ((0.05, ":"), (0.10, "-.")):
        ax.axvline(thr[f"S_at_{int(q * 100)}pct"], color=ts.MUTED, lw=0.8, ls=ls)
    ax.set(xscale="log", yscale="log", xlabel=r"$S_T=\sum_k\eta_k\lambda$ (hidden)",
           ylabel=r"$\|W_T-p_TW_0\|$ / no-decay walk $\sqrt{\sum\eta_k^2}/\sigma_0$",
           title="Decay acts through $S_T$ alone (all completed runs)", ylim=(0.08, 1.6))
    ax.legend(fontsize=6)
    ax = axes[1]  # residual against S
    for a in (0.5, 1.0):
        pts = [x for x in rows if x["alpha"] == a and x["S"] > 0 and x["lr"] <= 2.01e-2]
        ax.scatter([x["S"] for x in pts], [x["measured_over_free"] / x["f"] for x in pts], s=8,
                   color=ts.ALPHA_COLOR[a], alpha=0.6, lw=0)
    ax.axhline(0.92, color="k", lw=0.9, ls="--")
    ax.set(xscale="log", xlabel=r"$S_T$", ylabel="measured / model", ylim=(0.5, 1.6),
           title=r"Residual, $\eta_{base}\leq 2\times10^{-2}$")
    ax = axes[2]  # per module, alpha 1/2, x1
    sel = {}
    for x in rows:
        if x["stage"] == hx.STAGE and x["alpha"] == 0.5 and abs(x["lr"] - 1e-2) < 1e-12 and x["rule"] == "relative":
            if x["depth"] not in sel or x["name"].startswith(hx.PRIMARY.get(x["depth"], "p4")):
                sel[x["depth"]] = x
    Ls = sorted(sel)
    cols = dict(zip(HIDDEN, ["#2a78d6", "#5b9be6", "#9cc0ef", "#1a4f99", "#1baf7a", "#6fd0a8", "#0d6b48"]))
    for m in HIDDEN:
        ax.plot(Ls, [sel[L][f"{m}_over_walk"] for L in Ls], marker="o", ms=3, color=cols[m], label=m)
    ax.axhline(0.92, color="k", lw=0.9, ls="--")
    ax.set(xscale="log", xlabel="depth $L$", ylabel="measured / walk model", ylim=(0.4, 2.6),
           title=r"Per module, $\alpha=1/2$, $\eta_{base}=10^{-2}$")
    ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"wd_collapse.{ext}")
    return {"thresholds": thr, "rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--tag", help="output file measure_<tag>.jsonl (default: the shard index)")
    a = ap.parse_args()
    if a.measure:
        measure(a.shard, a.nshards, a.tag)
    else:
        main()
