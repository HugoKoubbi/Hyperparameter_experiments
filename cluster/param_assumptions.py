"""Which assumptions of muP, depth-muP and CompleteP hold in a trained recipe-2 network, measured on checkpoints.

For a checkpoint W_t and its own initialization W_0 (rebuilt from the config), on a fixed batch of held-out windows:

Forward stability
  resid_rms[l]      rms of the residual stream entering block l (and after the last block)
  branch_share[l]   rms(m_L^-alpha F_l) / rms(h_l): one block's share of the stream, in the initial network (its own
                    forward) and in the trained one (depth-muP designs it ~ L^-alpha at init)
Feature learning (depth-muP / CompleteP), per block and branch (attention, MLP), on the TRAINED network's block inputs
  disp[l]           |dW| / |W_0| of the block's matrices (CompleteP: Theta(1) at alpha = 1, ~ L^-1/2 at alpha = 1/2)
  new_share[l]      |F(W_t; x) - F(W_0; x)| / |F(W_t; x)|: share of the block's output that training created (1 = all)
  nonlin_init/mid   |F(W_t) - F(W_0) - J dW| / |F(W_t) - F(W_0)|, J at W_0 or at the midpoint (exact for a quadratic):
                    how far the block's change is from its linearization in the weights (CompleteP: Theta(1) at
                    alpha = 1 = "complete", -> 0 at alpha = 1/2 = lazy); J dW by central finite differences
  coherence         kappa = |sum_l c_l|^2 / sum_l |c_l|^2 with c_l = m_L^-alpha (F(W_t) - F(W_0)): 1 if the blocks'
                    contributions to the stream are uncorrelated, 2L (attention + MLP) if they all point the same way;
                    depth-muP's Theta(1) total feature change with Theta(1/L) per block needs them to add coherently
  total_change      |sum_l c_l| / |h_L|
Alignment (muP), per hidden matrix kind, with the matrix's actual input X on the batch
  align[M]          a = 1/2 + ln(A) / ln(n_in), A = |M X| / (|M|_F |X|_F / sqrt(n_in)): a = 1/2 when M acts on X like a
                    random matrix (CLT, M X ~ sqrt(n)), a = 1 when M's rows are aligned with X (M X ~ n). muP assumes 1/2
                    for W_0 and 1 for the updates; reported for W_0, dW = W_t - W_0 and W_t
  spec[M]           |dW|_op / |W_0|_op and the stable rank |dW|_F^2 / |dW|_op^2
Backward
  delta_rms[l]      rms of dL/dh_l (the residual-stream gradient) along depth, and rms(delta) * rms(h) (scale-free)
  grad_block[l]     Frobenius norm of the hidden-matrix gradient of block l (depth-muP: ~ m_L^-alpha)
Optimizer (checkpoints with Adam moments)
  eps_share         share of hidden coordinates with sqrt(v_hat) < 10 eps (Adam's eps not negligible there)

  .venv/bin/python cluster/param_assumptions.py RUN_DIR [...]   -> results/param_assumptions/<run>_step<step>.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.func import functional_call

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depthlab import checkpoint as ckpt  # noqa: E402
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.data import fixed_windows  # noqa: E402
from depthlab.init_state import load_init  # noqa: E402
from depthlab.model import lm_loss  # noqa: E402

OUT = ROOT / "results" / "param_assumptions"
KINDS = {"w_qkv": "attn.w_qkv", "w_out": "attn.w_out", "w_gate_up": "mlp.w_gate_up", "w_down": "mlp.w_down"}


def rms(t: torch.Tensor) -> float:
    return float(t.detach().float().pow(2).mean().sqrt())


def fro(t: torch.Tensor) -> float:
    return float(t.float().pow(2).sum().sqrt())


def branch_fns(block):
    def f_attn(p, h):
        x = functional_call(block.attn_norm, {"weight": p["attn_norm.weight"]}, (h,))
        return functional_call(block.attn, {"w_qkv": p["attn.w_qkv"], "w_out": p["attn.w_out"]}, (x, None, "p"))

    def f_mlp(p, h):
        x = functional_call(block.mlp_norm, {"weight": p["mlp_norm.weight"]}, (h,))
        return functional_call(block.mlp, {"w_gate_up": p["mlp.w_gate_up"], "w_down": p["mlp.w_down"]}, (x, None, "p"))

    keys = {"attn": ("attn_norm.weight", "attn.w_qkv", "attn.w_out"),
            "mlp": ("mlp_norm.weight", "mlp.w_gate_up", "mlp.w_down")}
    return {"attn": f_attn, "mlp": f_mlp}, keys


@torch.no_grad()
def feature_tests(model, init, trace, mult, fd_eps=1e-3):
    per_block = []
    contrib = []
    for i, block in enumerate(model.blocks):
        fns, keys = branch_fns(block)
        own = {n: p.detach() for n, p in block.named_parameters()}
        ini = {n: init[f"blocks.{i}.{n}"].to(p.device).float() for n, p in block.named_parameters()}
        rec = {}
        inputs = {"attn": trace[f"block{i}.resid_in"],
                  "mlp": trace[f"block{i}.resid_in"] + trace[f"block{i}.attn_branch_scaled"]}
        for br in ("attn", "mlp"):
            h = inputs[br]
            pt = {k: own[k] for k in keys[br]}
            p0 = {k: ini[k] for k in keys[br]}
            dp = {k: pt[k] - p0[k] for k in keys[br]}
            Ft, F0 = fns[br](pt, h), fns[br](p0, h)
            dF = Ft - F0
            lin = {}
            for tag, base in (("init", p0), ("mid", {k: p0[k] + 0.5 * dp[k] for k in dp})):
                plus = fns[br]({k: base[k] + fd_eps * dp[k] for k in dp}, h)
                minus = fns[br]({k: base[k] - fd_eps * dp[k] for k in dp}, h)
                JdW = (plus - minus) / (2 * fd_eps)
                lin[tag] = fro(dF - JdW) / fro(dF)
            mats = [k for k in keys[br] if not k.endswith("norm.weight")]
            disp = math.sqrt(sum(fro(dp[k]) ** 2 for k in mats) / sum(fro(p0[k]) ** 2 for k in mats))
            rec[br] = {"new_share": fro(dF) / fro(Ft), "nonlin_init": lin["init"], "nonlin_mid": lin["mid"],
                       "disp": disp, "branch_share_t": rms(mult * Ft) / rms(h)}
            contrib.append(mult * dF)
        per_block.append(rec)
    S = torch.stack(contrib).sum(0)
    kappa = fro(S) ** 2 / sum(fro(c) ** 2 for c in contrib)
    return per_block, {"kappa": kappa, "kappa_over_2L": kappa / len(contrib),
                       "total_change": fro(S) / fro(trace["resid_final"])}


@torch.no_grad()
def alignment(model, init, trace):
    out = {k: {"a_W0": [], "a_dW": [], "a_Wt": [], "op_ratio": [], "stable_rank_dW": []} for k in KINDS}
    for i, block in enumerate(model.blocks):
        B, T, W = trace[f"block{i}.attn_norm_out"].shape
        X = {"w_qkv": trace[f"block{i}.attn_norm_out"],
             "w_out": trace[f"block{i}.attn.attn_out"].transpose(1, 2).reshape(B, T, -1),
             "w_gate_up": trace[f"block{i}.mlp_norm_out"],
             "w_down": trace[f"block{i}.mlp.act"]}
        for k, name in KINDS.items():
            Wt = dict(block.named_parameters())[name].detach().float()
            W0 = init[f"blocks.{i}.{name}"].to(Wt.device).float()
            dW = Wt - W0
            x = X[k].reshape(-1, X[k].shape[-1]).float()
            n_in = x.shape[1]
            for tag, M in (("W0", W0), ("dW", dW), ("Wt", Wt)):
                A = fro(x @ M.T) / (fro(M) * fro(x) / math.sqrt(n_in))
                out[k][f"a_{tag}"].append(0.5 + math.log(A) / math.log(n_in))
            sv_d = torch.linalg.svdvals(dW.cpu())
            sv_0 = torch.linalg.svdvals(W0.cpu())
            out[k]["op_ratio"].append(float(sv_d[0] / sv_0[0]))
            out[k]["stable_rank_dW"].append(float((sv_d ** 2).sum() / sv_d[0] ** 2))
    return {k: {m: sum(v) / len(v) for m, v in d.items()} | {"per_block_a_dW": d["a_dW"]} for k, d in out.items()}


def backward_tests(model, x, y, mult, alpha):
    model.zero_grad(set_to_none=True)
    e = model.embedding(x)
    h = e
    hs = []
    for block in model.blocks:
        h.retain_grad()
        hs.append(h)
        h = block(h, None, "b")
    h.retain_grad()
    hs.append(h)
    logits = model.readout(model.final_norm(h)) * model.readout_multiplier
    loss = lm_loss(logits, y)
    loss.backward()
    n_tok = x.numel()
    d_rms = [rms(t.grad) * n_tok for t in hs]
    dh = [rms(t.grad) * n_tok * rms(t) for t in hs]
    gb = []
    for block in model.blocks:
        gb.append(math.sqrt(sum(float(dict(block.named_parameters())[n].grad.pow(2).sum()) for n in KINDS.values())))
    return {"loss": float(loss), "delta_rms": d_rms, "delta_times_h": dh, "grad_block": gb}


def run(run_dir: Path, n_seq: int, device: str) -> dict:
    from depthlab.train import build

    raw = json.loads((run_dir / "config.json").read_text())
    cfg = from_dict(raw.get("config", raw))
    validate(cfg)
    payload = ckpt.load(ckpt.latest_full(run_dir), "full")
    model, scaling, optimizer = build(cfg, "cpu")
    model.load_state_dict(payload["model"], strict=True)
    try:
        init = load_init(run_dir)["model"]
    except RuntimeError:  # unreadable snapshot: rebuild from the config (exact on this machine)
        from depthlab.init_state import rebuild_init

        init = rebuild_init(run_dir)["model"]
    model.to(device).eval()
    L, alpha = cfg.model.depth, cfg.param.alpha
    mult = scaling.residual_multiplier
    xs, ys, _ = fixed_windows(cfg.data.manifest, "val", n_seq, cfg.model.context_length)
    x, y = xs.to(device), ys.to(device)
    t0 = time.perf_counter()
    trace: dict = {}
    with torch.no_grad():
        model(x, trace=trace)
    resid = [rms(trace[f"block{i}.resid_in"]) for i in range(L)] + [rms(trace["resid_final"])]
    model0, _, _ = build(cfg, "cpu")
    model0.load_state_dict(init, strict=True)
    model0.to(device).eval()
    tr0: dict = {}
    with torch.no_grad():
        model0(x, trace=tr0)
    resid0 = [rms(tr0[f"block{i}.resid_in"]) for i in range(L)] + [rms(tr0["resid_final"])]
    share0 = [{"attn": rms(tr0[f"block{i}.attn_branch_scaled"]) / rms(tr0[f"block{i}.resid_in"]),
               "mlp": rms(tr0[f"block{i}.mlp_branch_scaled"]) / rms(tr0[f"block{i}.resid_in"]
                                                                   + tr0[f"block{i}.attn_branch_scaled"])}
              for i in range(L)]
    del tr0, model0
    per_block, coh = feature_tests(model, init, trace, mult)
    align = alignment(model, init, trace)
    del trace
    back = backward_tests(model, x, y, mult, alpha)
    res = {"run": run_dir.name, "dir": str(run_dir.relative_to(ROOT)), "step": payload["step"], "T": cfg.total_steps,
           "alpha": alpha, "L": L, "W": cfg.model.d_model, "lr": cfg.optim.lr, "rule": cfg.param.depth_weight_decay,
           "m_L": scaling.m_L, "branch_mult": mult, "resid_rms": resid, "resid_rms_init": resid0,
           "branch_share_init": share0, "blocks": per_block, "coherence": coh,
           "align": align, "backward": back}
    if not payload.get("optimizer_state_removed") and payload.get("optimizer", {}).get("state"):
        pg = payload["optimizer"]["param_groups"]
        order = [(n, g["eps"]) for g in pg for n in g["tensor_names"]]
        b2 = scaling.betas[1]
        small = tot = 0
        ratios = []
        for i, st in payload["optimizer"]["state"].items():
            n, eps = order[int(i)]
            if not any(n.endswith(s) for s in KINDS.values()):
                continue
            sv = (st["exp_avg_sq"].float() / (1 - b2 ** float(st["step"]))).sqrt()
            small += int((sv < 10 * eps).sum())
            tot += sv.numel()
            ratios.append(float(sv.median()) / eps)
        res["eps"] = {"share_below_10eps": small / tot, "median_sqrtv_over_eps": sorted(ratios)[len(ratios) // 2]}
    res["seconds"] = time.perf_counter() - t0
    return res


def summary_line(r: dict) -> str:
    def m(br, key):
        return sum(b[br][key] for b in r["blocks"]) / len(r["blocks"])

    a = r["align"]
    sh0 = sum(b["mlp"] for b in r["branch_share_init"]) / r["L"]
    s = (f"{r['run']} @{r['step']}: a={r['alpha']:g} L={r['L']} | h_L/h_0 init {r['resid_rms_init'][-1] / r['resid_rms_init'][0]:.2f}"
         f" trained {r['resid_rms'][-1] / r['resid_rms'][0]:.1f} | share init {sh0:.3f} trained {m('mlp', 'branch_share_t'):.3f}"
         f" | disp attn {m('attn', 'disp'):.2f} mlp {m('mlp', 'disp'):.2f} | new {m('mlp', 'new_share'):.2f}"
         f" | nonlin(mid) attn {m('attn', 'nonlin_mid'):.2f} mlp {m('mlp', 'nonlin_mid'):.2f}"
         f" | kappa/2L {r['coherence']['kappa_over_2L']:.2f} | a_dW qkv {a['w_qkv']['a_dW']:.2f} out {a['w_out']['a_dW']:.2f}"
         f" in {a['w_gate_up']['a_dW']:.2f} down {a['w_down']['a_dW']:.2f} (W0 {a['w_gate_up']['a_W0']:.2f})"
         f" | op {a['w_gate_up']['op_ratio']:.2f} srank {a['w_gate_up']['stable_rank_dW']:.1f}")
    b = r["backward"]
    s += (f" | delta*h first/last {b['delta_times_h'][0] / b['delta_times_h'][-1]:.2f}"
          f" | grad_block {sum(b['grad_block']) / r['L']:.3e}")
    if "eps" in r:
        s += f" | eps share {r['eps']['share_below_10eps']:.4f}"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for r in args.runs:
        try:
            res = run((ROOT / r).resolve(), args.seq, args.device)
        except RuntimeError as e:  # truncated checkpoint file
            print(f"{r}: skipped, unreadable checkpoint ({str(e)[:60]})", flush=True)
            continue
        (OUT / f"{res['run']}_step{res['step']}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(summary_line(res), f"({res['seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
