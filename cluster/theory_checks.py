"""Theory checks on finished runs: each run's final checkpoint against its own initialization, on CPU, next to
the checkpoints (on the cluster). Writes one small JSON per run; nothing large leaves the cluster.

  # on the cluster (CPU, debug partition): one chunk of a stage, resumable (finished runs are skipped)
  .venv/bin/python cluster/theory_checks.py --stage stage_a --chunk 0 --chunks 10
  # one run directory (tests)
  .venv/bin/python cluster/theory_checks.py --run-dir runs/x --out /tmp/checks

Output: results/seed_transfer/theory_checks/<stage>/<run name>.json (fetched by cluster/fetch_seed_transfer.sh).

What it measures (report: results/nsf_convergence/report_2026-11-14_nsf_convergence.tex, "theory checks"):
  weights   per tensor: RMS at init and at the end, RMS of the change, relative change; for matrices the spectral
            norms of W_0, W_end and W_end - W_0. Adam state: sqrt(v_hat) against the tensor's eps, and the size of
            the last normalized update m_hat / (sqrt(v_hat) + eps).
  blocks    on a fixed probe set, for the trained and the initial network (each on its own residual stream):
            RMS of the stream entering each block, of the attention and MLP branches and of the block increment;
            mean token cosine; the relative change of the stream between init and end (same tokens).
  linear    per block, at the trained network's own block input h: the change of the block's increment
            Delta(h; theta_end) - Delta(h; theta_0), its first-order prediction D_theta Delta(h; theta_0)[theta_end - theta_0]
            (one forward-mode JVP) and the relative error of that prediction. Small: the expansion around theta_0
            (first step of the draft's proof) still holds at the end of training.
  kernel    per block, random parameter directions v (Gaussian, scaled to each tensor's RMS at init):
            |J(theta_end) v - J(theta_0) v| / |J(theta_0) v|, a proxy for the change of the per-unit tangent kernel,
            which the NSF drift evaluates at theta_0.
  regroup   sub-networks: groups of k consecutive blocks applied in parallel, h -> h + sum_j Delta_j(h), for every
            power of two k up to the depth; loss difference, KL(full || sub-network) per token and relative error
            of the final stream, for the trained and the initial network.
Attention is computed with the explicit (math) kernel so that forward-mode differentiation is available.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depthlab import checkpoint as ckpt  # noqa: E402
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.data import fixed_windows  # noqa: E402
from depthlab.model import build_model, lm_loss  # noqa: E402
from depthlab.parameterization import role_of, scaling_for  # noqa: E402
from depthlab.init_state import load_init  # noqa: E402

OUT = ROOT / "results" / "seed_transfer" / "theory_checks"
SCHEMA = 1


def rms(t: torch.Tensor) -> float:
    return t.double().pow(2).mean().sqrt().item()


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """|a| / |b| (Frobenius), 0 when both vanish."""
    nb = b.double().norm().item()
    na = a.double().norm().item()
    return na / nb if nb > 0 else (0.0 if na == 0 else math.inf)


def load_mapped(path: Path, kind: str) -> dict:
    """ckpt.load, memory-mapped: tensors are read from disk only when used, so the Adam moments cost no memory
    beyond the statistics that read them."""
    payload = torch.load(path / "state.pt", map_location="cpu", weights_only=False, mmap=True)
    if payload.get("schema_version") != ckpt.SCHEMA_VERSION or payload.get("kind") != kind:
        raise ValueError(f"{path}: expected a {kind!r} checkpoint of schema {ckpt.SCHEMA_VERSION}")
    return payload


def load_run(run_dir: Path):
    tgt = load_mapped(ckpt.latest_full(run_dir), "full")
    snap = run_dir / "snapshots" / "init"
    ref = load_mapped(snap, "weights") if (snap / "state.pt").exists() else load_init(run_dir)
    if ref["config_hash"] != tgt["config_hash"]:
        raise ValueError(f"{run_dir}: init snapshot and checkpoint come from different configurations")
    cfg = from_dict(tgt["config"])
    validate(cfg)
    scaling = scaling_for(cfg)
    models = []
    for state in (ref["model"], tgt["model"]):
        m = build_model(cfg.model, scaling)
        m.load_state_dict(state, strict=True, assign=True)  # use the loaded tensors: no second copy of the weights
        for block in m.blocks:
            block.attn.backend = "math"  # forward-mode AD through an explicit softmax
        models.append(m.eval())
    return cfg, scaling, models[0], models[1], tgt


def block_index(name: str) -> int | None:
    parts = name.split(".")
    return int(parts[1]) if parts[0] == "blocks" else None


# ----------------------------------------------------------------------------------------------- weights


def weight_stats(m0, mT, tgt, cfg) -> list[dict]:
    opt = tgt["optimizer"]
    group_of, state_of = {}, {}
    for g in opt["param_groups"]:
        for idx, name in zip(g["params"], g["tensor_names"]):
            group_of[name] = g
            if idx in opt["state"]:
                state_of[name] = opt["state"][idx]
    b1, b2 = cfg.optim.beta1, cfg.optim.beta2
    p0 = dict(m0.named_parameters())
    rows = []
    for name, wT in mT.named_parameters():
        w0, wT = p0[name].detach(), wT.detach()
        d = wT - w0
        row = {"name": name, "role": role_of(name), "block": block_index(name), "shape": list(w0.shape),
               "rms0": rms(w0), "rmsT": rms(wT), "drift_rms": rms(d), "drift_rel": rms(d) / (rms(w0) + 1e-30)}
        if w0.ndim == 2:
            row.update(spec0=torch.linalg.matrix_norm(w0.double(), ord=2).item(),
                       specT=torch.linalg.matrix_norm(wT.double(), ord=2).item(),
                       spec_drift=torch.linalg.matrix_norm(d.double(), ord=2).item())
        g, s = group_of.get(name), state_of.get(name)
        if g is not None and s is not None and "exp_avg_sq" in s:
            step = float(s["step"])
            v_hat = s["exp_avg_sq"].double() / (1 - b2 ** step)
            m_hat = s["exp_avg"].double() / (1 - b1 ** step)
            sq = v_hat.sqrt()
            eps = float(g["eps"])
            upd = m_hat / (sq + eps)
            row["adam"] = {"eps": eps, "lr_final": float(g["lr"]), "lr_peak": cfg.optim.lr * float(g["lr_mult"]),
                           "weight_decay": float(g["weight_decay"]), "step": step,
                           "sqrt_v_median": sq.median().item(), "sqrt_v_rms": rms(sq),
                           "sqrt_v_over_eps_median": sq.median().item() / eps if eps > 0 else math.inf,
                           "frac_below_eps": (sq < eps).double().mean().item(),
                           "update_rms": rms(upd), "update_peak_rms": cfg.optim.lr * float(g["lr_mult"]) * rms(upd)}
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------- blocks


def token_cos(h: torch.Tensor) -> float:
    """Mean cosine between distinct token states of the same sequence."""
    u = F.normalize(h.double(), dim=-1)
    g = u @ u.transpose(-1, -2)
    T = h.shape[1]
    return ((g.sum(dim=(-1, -2)) - T) / (T * (T - 1))).mean().item()


def block_step(block, h, i):
    """One block: (attention branch, MLP branch, output), each branch already multiplied."""
    mult = block.branch_multiplier
    a = mult * block.attn(block.attn_norm(h), None, f"block{i}.attn")
    h1 = h + a
    m = mult * block.mlp(block.mlp_norm(h1), None, f"block{i}.mlp")
    return a, m, h1 + m


@torch.no_grad()
def stream(model, idx):
    """Residual stream entering every block (kept: used on the small JVP batch only), final stream, logits."""
    h = model.embedding(idx)
    ins = []
    for i, block in enumerate(model.blocks):
        ins.append(h)
        h = block_step(block, h, i)[2]
    return ins, h, model.readout(model.final_norm(h)) * model.readout_multiplier


@torch.no_grad()
def block_stats(m0, mT, x, y) -> tuple[list[dict], dict]:
    """Both networks advance block by block on the probe set; statistics are taken on the fly, so memory holds two
    residual streams rather than every block's activations."""
    h = {"init": m0.embedding(x), "end": mT.embedding(x)}
    rows = []
    for i, (b0, bT) in enumerate(zip(m0.blocks, mT.blocks)):
        row = {"block": i, "stream_change_rel": rel(h["end"] - h["init"], h["init"])}
        for tag, block in (("init", b0), ("end", bT)):
            a, m, nxt = block_step(block, h[tag], i)
            row[tag] = {"stream_rms": rms(h[tag]), "attn_rms": rms(a), "mlp_rms": rms(m), "increment_rms": rms(a + m),
                        "token_cos": token_cos(h[tag])}
            h[tag] = nxt
        rows.append(row)
    out = {}
    for tag, model in (("init", m0), ("end", mT)):
        out[f"loss_{tag}"] = lm_loss(model.readout(model.final_norm(h[tag])) * model.readout_multiplier, y).item()
    out["final_stream_change_rel"] = rel(h["end"] - h["init"], h["init"])
    out["final_stream_rms"] = {"init": rms(h["init"]), "end": rms(h["end"])}
    return rows, out


# ----------------------------------------------------------------------------------------------- linearization


def linear_and_kernel(m0, mT, x, n_dirs: int, seed: int = 0) -> list[dict]:
    with torch.no_grad():
        ins = stream(mT, x)[0]
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for i, (b0, bT) in enumerate(zip(m0.blocks, mT.blocks)):
        h = ins[i].detach()
        p0 = {n: p.detach() for n, p in b0.named_parameters()}
        pT = {n: p.detach() for n, p in bT.named_parameters()}
        delta = {n: pT[n] - p0[n] for n in p0}
        f0 = lambda P: functional_call(b0, P, (h, None, f"block{i}")) - h  # noqa: E731
        fT = lambda P: functional_call(bT, P, (h, None, f"block{i}")) - h  # noqa: E731
        with torch.no_grad():
            DT = fT(pT)
        D0, JD = jvp(f0, (p0,), (delta,))
        change = DT - D0
        row = {"block": i, "increment_rms_init_params": rms(D0), "increment_rms_end_params": rms(DT),
               "function_change_rel": rel(change, D0), "first_order_rel": rel(JD, D0),
               "linearization_error_rel": rel(change - JD, change)}
        kd = []
        for _ in range(n_dirs):
            v = {n: torch.randn(p.shape, generator=gen) * (rms(p) + 1e-12) for n, p in p0.items()}
            _, J0v = jvp(f0, (p0,), (v,))
            _, JTv = jvp(fT, (pT,), (v,))
            kd.append(rel(JTv - J0v, J0v))
        row["kernel_change_rel"] = kd
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------- regrouping


@torch.no_grad()
def regrouped(model, idx, k: int):
    h = model.embedding(idx)
    blocks = model.blocks
    for g in range(0, len(blocks), k):
        h = h + sum(blocks[j](h, None, f"block{j}") - h for j in range(g, g + k))
    return h, model.readout(model.final_norm(h)) * model.readout_multiplier


@torch.no_grad()
def regroup_stats(m0, mT, x, y) -> dict:
    L = len(mT.blocks)
    ks = [2 ** e for e in range(int(math.log2(L)) + 1) if L % (2 ** e) == 0]
    out = {}
    for tag, m in (("init", m0), ("end", mT)):
        hF, lF = regrouped(m, x, 1)
        logp_full = F.log_softmax(lF.double(), dim=-1)
        loss_full = lm_loss(lF, y).item()
        rows = []
        for k in ks[1:]:
            hk, lk = regrouped(m, x, k)
            logp_k = F.log_softmax(lk.double(), dim=-1)
            kl = (logp_full.exp() * (logp_full - logp_k)).sum(-1).mean().item()
            rows.append({"k": k, "depth": L // k, "loss": lm_loss(lk, y).item(), "loss_minus_full": lm_loss(lk, y).item() - loss_full,
                         "kl_full_to_sub": kl, "final_stream_error_rel": rel(hk - hF, hF)})
        out[tag] = {"loss_full": loss_full, "subnetworks": rows}
    return out


# ----------------------------------------------------------------------------------------------- driver


def check_run(run_dir: Path, args) -> dict:
    t0 = time.perf_counter()
    cfg, scaling, m0, mT, tgt = load_run(run_dir)
    length = min(args.probe_len, cfg.model.context_length)
    x, y, _ = fixed_windows(cfg.data.manifest, "val", args.probe_seqs, length)
    xj = x[: args.jvp_seqs, : min(args.jvp_len, length)]
    timings = {}
    t = time.perf_counter()
    weights = weight_stats(m0, mT, tgt, cfg)
    tgt.pop("optimizer")  # the Adam moments are not needed any more
    timings["weights"] = time.perf_counter() - t
    t = time.perf_counter()
    blocks, summary = block_stats(m0, mT, x, y)
    timings["blocks"] = time.perf_counter() - t
    t = time.perf_counter()
    linear = linear_and_kernel(m0, mT, xj, args.dirs)
    timings["linear"] = time.perf_counter() - t
    t = time.perf_counter()
    regroup = regroup_stats(m0, mT, x, y)
    timings["regroup"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t0
    m = cfg.model
    return {
        "schema": SCHEMA, "run_dir": str(run_dir), "run_id": tgt["run_id"], "step": tgt["step"], "tokens": tgt["tokens"],
        "shape": {"width": m.width, "head_dim": m.head_dim, "heads": m.n_heads, "depth": m.depth, "ffn_dim": m.ffn_dim},
        "param": {"preset": cfg.param.preset, "alpha": cfg.param.alpha, "base_depth": cfg.param.base_depth,
                  "base_width": cfg.param.base_width},
        "optim": {"lr": cfg.optim.lr, "eps": cfg.optim.eps, "weight_decay": cfg.optim.weight_decay,
                  "beta1": cfg.optim.beta1, "beta2": cfg.optim.beta2, "decay": cfg.optim.decay},
        "seed": cfg.train.seed,
        "scaling": {"m_L": scaling.m_L, "m_w": scaling.m_w, "residual_multiplier": scaling.residual_multiplier},
        "probe": {"sequences": args.probe_seqs, "length": length, "jvp_sequences": int(xj.shape[0]),
                  "jvp_length": int(xj.shape[1]), "kernel_directions": args.dirs},
        "summary": summary, "weights": weights, "blocks": blocks, "linear": linear, "regroup": regroup,
        "timings_s": timings, "threads": torch.get_num_threads(),
    }


def stage_runs(stage: str, include_replicates: bool) -> list[tuple[str, Path]]:
    manifest = json.loads((ROOT / "configs" / "seed_transfer" / stage / "manifest.json").read_text())
    out = []
    for e in manifest["runs"]:
        if e.get("replicate", 0) and not include_replicates:
            continue
        run_dir = ROOT / e["run_dir"]
        status = run_dir / "status.json"
        if status.exists() and json.loads(status.read_text()).get("status") == "completed":
            out.append((e["name"], run_dir))
    return out


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), default=float) + "\n")  # compact: 40-150 KB per run
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", help="seed-transfer stage (stage_a, var, scale, ...)")
    p.add_argument("--run-dir", type=Path, help="one run directory instead of a stage")
    p.add_argument("--chunk", type=int, default=0, help="this job's chunk (e.g. $SLURM_ARRAY_TASK_ID)")
    p.add_argument("--chunks", type=int, default=1, help="number of chunks the stage is split into")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--include-replicates", action="store_true")
    p.add_argument("--probe-seqs", type=int, default=8)
    p.add_argument("--probe-len", type=int, default=256)
    p.add_argument("--jvp-seqs", type=int, default=2)
    p.add_argument("--jvp-len", type=int, default=128)
    p.add_argument("--dirs", type=int, default=2, help="random directions for the kernel-change proxy")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="at most this many runs (timing tests)")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    if args.run_dir:
        out_dir = args.out or OUT / "single"
        runs = [(args.run_dir.name, args.run_dir)]
    elif args.stage:
        out_dir = args.out or OUT / args.stage
        runs = stage_runs(args.stage, args.include_replicates)[args.chunk :: args.chunks]
    else:
        p.error("give --stage or --run-dir")
    done = failed = 0
    for name, run_dir in runs[: args.limit]:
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
        print(f"{name}: {res['timings_s']['total']:.1f} s  loss end {res['summary']['loss_end']:.3f}", flush=True)
    print(f"chunk {args.chunk}/{args.chunks}: {done} written, {failed} failed, {len(runs)} in chunk", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
