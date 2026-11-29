"""Per-step alignment (the muP assumption) of the actual Adam step and of its mean, on checkpoints with Adam moments.

muP's Adam rule eta_h ~ 1/n assumes each update dW is aligned with the matrix's input X, so that dW X ~ n eta (a = 1);
a random (noise) update gives dW X ~ sqrt(n) eta (a = 1/2), and its feature change then vanishes with width. For each
hidden matrix kind, on held-out windows (X from the network's own forward):
  a_step     alignment of the actual next step U = m_hat / sqrt(v_hat) (what the optimizer applies)
  a_mean     alignment of the mean step u_bar = mu / sqrt(v_hat) (mu = mean gradient over 2 x 24 microbatches; cross-
             half inner products, so the probe noise cancels)
  feat_step  |eta U X| / |W X|: relative change of the matrix's output per step; feat_mean the same for the mean step
  mean_share |eta u_bar X|^2 / |eta U X|^2: share of the per-step feature change carried by the mean
with a = 1/2 + ln(A)/ln(n_in), A = |M X| / (|M|_F |X|_F / sqrt(n_in)).

  .venv/bin/python cluster/step_alignment.py RUN_DIR [...]  -> results/param_assumptions/step_<run>_step<step>.json
"""

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
from depthlab import checkpoint as ckpt  # noqa: E402
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.data import fixed_windows  # noqa: E402
from gradient_persistence import mean_grads  # noqa: E402

OUT = ROOT / "results" / "param_assumptions"
KINDS = {"w_qkv": "attn.w_qkv", "w_out": "attn.w_out", "w_gate_up": "mlp.w_gate_up", "w_down": "mlp.w_down"}


def inputs(trace, i):
    B, T, _ = trace[f"block{i}.attn_norm_out"].shape
    X = {"w_qkv": trace[f"block{i}.attn_norm_out"],
         "w_out": trace[f"block{i}.attn.attn_out"].transpose(1, 2).reshape(B, T, -1),
         "w_gate_up": trace[f"block{i}.mlp_norm_out"], "w_down": trace[f"block{i}.mlp.act"]}
    return {k: v.reshape(-1, v.shape[-1]).float() for k, v in X.items()}


def main():
    from depthlab.train import build

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    for r in sys.argv[1:]:
        run_dir = (ROOT / r).resolve()
        raw = json.loads((run_dir / "config.json").read_text())
        cfg = from_dict(raw.get("config", raw))
        validate(cfg)
        payload = ckpt.load(ckpt.latest_full(run_dir), "full")
        model, scaling, optimizer = build(cfg, dev)
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        model.train()
        from depthlab.optim import lr_scale, set_lr

        set_lr(optimizer, cfg.optim.lr, lr_scale(payload["tokens"], cfg))
        eta = {n: g["lr"] for g in optimizer.param_groups for n in g["tensor_names"]}
        b1, b2 = scaling.betas
        names = dict(model.named_parameters())
        tracked = {f"blocks.{i}.{nm}": names[f"blocks.{i}.{nm}"] for i in range(cfg.model.depth) for nm in KINDS.values()}
        U, V = {}, {}
        for p, st in optimizer.state.items():
            n = next(k for k, v in names.items() if v is p)
            if n in tracked:
                t = float(st["step"])
                V[n] = (st["exp_avg_sq"] / (1 - b2 ** t)).sqrt()
                U[n] = (st["exp_avg"] / (1 - b1 ** t)) / (V[n] + 1e-12)
        xs, ys, _ = fixed_windows(cfg.data.manifest, "val", 2 * 24 * 8 + 8, cfg.model.context_length)
        halves, _, _ = mean_grads(model, tracked, xs[:384].to(dev), ys[:384].to(dev), 8)
        trace = {}
        with torch.no_grad():
            model(xs[384:392].to(dev), trace=trace)
        agg = {k: {"a_step": [], "a_mean": [], "feat_step": [], "feat_mean": [], "mean_share": []} for k in KINDS}
        with torch.no_grad():
            for i in range(cfg.model.depth):
                X = inputs(trace, i)
                for k, nm in KINDS.items():
                    n = f"blocks.{i}.{nm}"
                    x = X[k]
                    nin = x.shape[1]
                    W = tracked[n].detach().float()
                    WX = float((x @ W.T).pow(2).sum().sqrt())
                    u = U[n].float()
                    uX2 = float((x @ u.T).pow(2).sum())
                    A = math.sqrt(uX2) / (float(u.pow(2).sum().sqrt()) * float(x.pow(2).sum().sqrt()) / math.sqrt(nin))
                    ua, ub = halves[0][n] / V[n], halves[1][n] / V[n]
                    cross_X = float(((x @ ua.T) * (x @ ub.T)).sum())
                    cross = float((ua * ub).sum())
                    agg[k]["a_step"].append(0.5 + math.log(A) / math.log(nin))
                    if cross > 0 and cross_X > 0:
                        Am = math.sqrt(cross_X * nin / (cross * float(x.pow(2).sum())))
                        agg[k]["a_mean"].append(0.5 + math.log(Am) / math.log(nin))
                        agg[k]["feat_mean"].append(eta[n] * math.sqrt(cross_X) / WX)
                        agg[k]["mean_share"].append(cross_X / uX2)
                    agg[k]["feat_step"].append(eta[n] * math.sqrt(uX2) / WX)
        res = {"run": run_dir.name, "step": payload["step"], "alpha": cfg.param.alpha, "L": cfg.model.depth,
               "kinds": {k: {m: (sum(v) / len(v) if v else float("nan")) for m, v in d.items()} for k, d in agg.items()}}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"step_{run_dir.name}_step{payload['step']}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(f"{run_dir.name} @{payload['step']}: " + "  ".join(
            f"{k}: a_step {d['a_step']:.2f} a_mean {d['a_mean']:.2f} feat/step {d['feat_step']:.1e} mean share {d['mean_share']:.2f}"
            for k, d in res["kinds"].items()), flush=True)


if __name__ == "__main__":
    main()
