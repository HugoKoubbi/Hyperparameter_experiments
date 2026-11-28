"""Are consecutive blocks close? Distance between the laws of their units, and between their functions.

In the mean-field depth limit a block is the empirical measure of its units, and the law of the units should
vary continuously with depth; individual units are i.i.d. at init and exchangeable, so only their law can be
compared across layers. Particles (pre-norm gains folded into the input weights, so a particle is what the
block computes):

- `mlp`: unit j = (gate_j, up_j, down_j) in R^{3W}: rows of W_gate and W_up, column of W_down (N = ffn_dim);
- `attn_qk`: head h -> A_h = W_q^h^T W_k^h in R^{W x W} (N = n_heads);
- `attn_ov`: head h -> B_h = W_o^h W_v^h in R^{W x W}.
  A_h and B_h are invariant to reparameterizations inside a head; QK and OV are separate laws so that neither
  scale dominates. The attention gate (gated configs) is not included.

Two distances between the empirical laws of blocks l and k (same N):

- energy coefficient (2E|X-Y| - E|X-X'| - E|Y-Y'|) / (2E|X-Y|), with the unbiased within-sample means: it
  averages 0 when the laws are equal (it can be slightly negative), 1 at most;
- sliced W2 over fixed random directions; its finite-N floor at layer l is SW2 between two random halves of
  the units divided by sqrt(2).

Baselines: the same distances at init (blocks i.i.d., so pure sampling noise), and the drift of each block's
law from its own init (paired units excluded from the energy cross term).

Functions: on the probe windows, the update u_k(h) = block_k(h) - h of every distinct block k applied to the
input h_l of every applied position l; cos(u_k(h_l), u_l(h_l)) and ||u_k - u_l|| / ||u_l||, mean over tokens.

A looped model shares its blocks across loops, so its laws compare the `depth` distinct blocks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from . import checkpoint as ckpt
from .init_state import load_init
from .config import from_dict, validate
from .data import fixed_windows
from .probe import _model

KINDS = ("mlp", "attn_qk", "attn_ov")
DIRECTIONS = 64  # random directions of the sliced W2


def unit_particles(state: dict, depth: int, n_heads: int) -> dict[str, list[torch.Tensor]]:
    """Per kind, one (N, d) float32 matrix of particles per distinct block."""
    out = {kind: [] for kind in KINDS}
    for i in range(depth):
        w = lambda name: state[f"blocks.{i}.{name}"].float()
        g_attn, g_mlp = w("attn_norm.weight"), w("mlp_norm.weight")
        q, k, v = (m * g_attn for m in w("attn.w_qkv").chunk(3, dim=0))  # W (g * x_hat) = (W diag g) x_hat
        gate, up = (m * g_mlp for m in w("mlp.w_gate_up").chunk(2, dim=0))
        o, down = w("attn.w_out"), w("mlp.w_down")
        width = q.shape[1]
        head_dim = width // n_heads
        qh, kh, vh = (m.view(n_heads, head_dim, width) for m in (q, k, v))
        oh = o.view(width, n_heads, head_dim).permute(1, 0, 2)  # (H, W, head_dim)
        out["mlp"].append(torch.cat([gate, up, down.T], dim=1))
        out["attn_qk"].append(torch.einsum("hai,haj->hij", qh, kh).flatten(1))
        out["attn_ov"].append(torch.einsum("hia,haj->hij", oh, vh).flatten(1))
    return out


def _mean_distance(x: torch.Tensor, y: torch.Tensor, skip_diagonal: bool) -> float:
    d = torch.cdist(x, y).double()
    if not skip_diagonal:
        return d.mean().item()
    n = d.shape[0]
    return ((d.sum() - d.diagonal().sum()) / (n * n - n)).item()


def energy_coefficient(xy: float, xx: float, yy: float) -> float:
    return (2 * xy - xx - yy) / (2 * xy)


def sliced_w2(x: torch.Tensor, y: torch.Tensor, directions: torch.Tensor) -> float:
    """sqrt of the mean over directions of the 1-D W2^2 between the projected samples (equal sizes: sorted matching)."""
    px, py = (torch.sort(z @ directions, dim=0).values.double() for z in (x, y))
    return (px - py).pow(2).mean().sqrt().item()


def _by_gap(m: list[list[float]]) -> list[float]:
    return [torch.tensor(m, dtype=torch.float64).diagonal(g).mean().item() for g in range(1, len(m))]


def _pairwise(sets: list[torch.Tensor], directions: torch.Tensor) -> tuple[list[list[float]], list[list[float]], list[float]]:
    within = [_mean_distance(x, x, True) for x in sets]
    n = len(sets)
    energy = [[0.0] * n for _ in range(n)]
    sw2 = [[0.0] * n for _ in range(n)]
    for l in range(n):
        for k in range(l + 1, n):
            e = energy_coefficient(_mean_distance(sets[l], sets[k], False), within[l], within[k])
            s = sliced_w2(sets[l], sets[k], directions)
            energy[l][k] = energy[k][l] = e
            sw2[l][k] = sw2[k][l] = s
    return energy, sw2, within


def law_distances(target: dict, init: dict, depth: int, n_heads: int, seed: int = 0) -> dict:
    trained, initial = unit_particles(target, depth, n_heads), unit_particles(init, depth, n_heads)
    generator = torch.Generator().manual_seed(seed)
    out = {}
    for kind in KINDS:
        sets, sets0 = trained[kind], initial[kind]
        n_units, dim = sets[0].shape
        directions = torch.randn(dim, DIRECTIONS, generator=generator)
        directions /= directions.norm(dim=0, keepdim=True)
        energy, sw2, within = _pairwise(sets, directions)
        energy0, sw2_0, within0 = _pairwise(sets0, directions)
        half = torch.randperm(n_units, generator=generator)
        a, b = half[: n_units // 2], half[n_units // 2 : 2 * (n_units // 2)]
        out[kind] = {
            "n_units": n_units, "dim": dim,
            "energy": energy, "energy_init": energy0,
            "energy_by_gap": _by_gap(energy), "energy_init_by_gap": _by_gap(energy0),
            "energy_drift": [energy_coefficient(_mean_distance(x, x0, True), w, w0)
                             for x, x0, w, w0 in zip(sets, sets0, within, within0)],
            "sw2": sw2, "sw2_init": sw2_0,
            "sw2_by_gap": _by_gap(sw2), "sw2_init_by_gap": _by_gap(sw2_0),
            "sw2_floor": [sliced_w2(x[a], x[b], directions) / math.sqrt(2) for x in sets],
            "sw2_drift": [sliced_w2(x, x0, directions) for x, x0 in zip(sets, sets0)],
            "rms": [x.pow(2).mean().sqrt().item() for x in sets],
            "rms_init": [x.pow(2).mean().sqrt().item() for x in sets0],
        }
    return out


@torch.no_grad()
def function_similarity(model: torch.nn.Module, x: torch.Tensor) -> dict:
    """cos(u_k(h_l), u_l(h_l)) and ||u_k(h_l) - u_l(h_l)|| / ||u_l(h_l)|| for applied position l and distinct block k."""
    applied = model.applied_blocks()
    blocks = list(model.blocks)
    h = model.embedding(x)
    cos = torch.zeros(len(applied), len(blocks), dtype=torch.float64)
    dist = torch.zeros_like(cos)
    for l, (_, own) in enumerate(applied):
        u_own = own(h, None, "") - h
        for k, other in enumerate(blocks):
            u = other(h, None, "") - h
            cos[l, k] = F.cosine_similarity(u, u_own, dim=-1).double().mean()
            dist[l, k] = ((u - u_own).norm(dim=-1) / u_own.norm(dim=-1).clamp_min(1e-30)).double().mean()
        h = h + u_own
    return {"cos": cos.tolist(), "relative_distance": dist.tolist(),
            "own_block": [blocks.index(b) for _, b in applied]}


@torch.no_grad()
def weights_report(run_dir: Path, function_sequences: int = 4, device: str = "cpu") -> dict:
    run_dir = Path(run_dir)
    target = ckpt.latest_full(run_dir)
    tgt = ckpt.load(target, "full")
    init = load_init(run_dir)
    cfg = from_dict(tgt["config"])
    validate(cfg)
    length = min(cfg.data.probe_length, cfg.model.context_length)
    x, _, _ = fixed_windows(cfg.data.manifest, "val", function_sequences, length)
    report = {
        "run_id": tgt["run_id"], "target": str(target), "step": tgt["step"], "tokens": tgt["tokens"],
        "preset": tgt["param_report"]["preset"], "alpha": tgt["param_report"]["alpha"],
        "width": cfg.model.width, "depth": cfg.model.depth, "loop_count": cfg.model.loop_count,
        "name": cfg.logging.name or run_dir.name,
        "laws": law_distances(tgt["model"], init["model"], cfg.model.depth, cfg.model.n_heads),
        "functions": {
            "trained": function_similarity(_model(cfg, tgt["model"]).to(device), x.to(device)),
            "init": function_similarity(_model(cfg, init["model"]).to(device), x.to(device)),
        },
    }
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    (out / f"weights_step_{tgt['step']:08d}.json").write_text(json.dumps(report, indent=2))
    return report


def format_weights(r: dict) -> str:
    lines = [f"# Laws of the units across depth: {r['name']} step {r['step']}, preset {r['preset']}", "",
             "Energy coefficient between the unit laws of blocks l and l+1 (0 = same law), mean over l; at init the "
             "blocks are i.i.d. Drift: trained law of a block vs its own init law. Sliced W2: adjacent vs finite-N floor.",
             "", "| kind | N units | adjacent (init) | adjacent | largest gap | drift from init | SW2 adjacent | SW2 floor |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    mean = lambda v: sum(v) / len(v)
    for kind, s in r["laws"].items():
        if not s["energy_by_gap"]:
            continue
        lines.append(f"| {kind} | {s['n_units']} | {s['energy_init_by_gap'][0]:+.3f} | {s['energy_by_gap'][0]:+.3f} | "
                     f"{s['energy_by_gap'][-1]:+.3f} | {mean(s['energy_drift']):+.3f} | "
                     f"{s['sw2_by_gap'][0]:.4g} | {mean(s['sw2_floor']):.4g} |")
    for state in ("init", "trained"):
        f = r["functions"][state]
        cos, own = torch.tensor(f["cos"]), f["own_block"]
        nxt = [cos[l, own[l] + 1].item() for l in range(len(own)) if own[l] + 1 < cos.shape[1]]
        if nxt:
            lines.append(f"\nfunctions ({state}): mean cos(u_(l+1)(h_l), u_l(h_l)) = {mean(nxt):+.3f}")
    return "\n".join(lines) + "\n"
