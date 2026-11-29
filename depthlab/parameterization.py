"""Width/depth parameterization: the single place where scaling rules live.

Sources (pinned in docs/parameterization_spec.md):
  [S1] Dey et al., arXiv:2505.01618v4, Table 1 and Appendix D (Eq. 38-40).
  [S3] EleutherAI/nanoGPT-mup @ 88458c3f, model.py configure_optimizers.

Everything here is a pure function of the resolved config. The model consumes the
forward multipliers and init stds; the optimizer consumes lr_mult, eps and weight decay.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .config import RunConfig

ROLES = ("embedding", "block_norm", "qk_norm", "hidden_matrix", "final_norm", "readout")

# Parameter name -> role. Packed tensors list their row slices so probes can address them.
_ROLE_PATTERNS = (
    (re.compile(r"embedding\.weight"), "embedding"),
    (re.compile(r"blocks\.\d+\.(attn_norm|mlp_norm)\.(weight|bias)"), "block_norm"),
    (re.compile(r"blocks\.\d+\.attn\.(q_norm|k_norm)\.weight"), "qk_norm"),
    # w_gate (attention gate, n_heads or 1 rows) maps width to gate logits like q/k/v; see the spec.
    (re.compile(r"blocks\.\d+\.attn\.(w_qkv|w_out|w_gate)"), "hidden_matrix"),
    (re.compile(r"blocks\.\d+\.mlp\.(w_gate_up|w_down)"), "hidden_matrix"),
    (re.compile(r"final_norm\.(weight|bias)"), "final_norm"),
    (re.compile(r"readout\.weight"), "readout"),
)


def role_of(name: str) -> str:
    matches = [role for pattern, role in _ROLE_PATTERNS if pattern.fullmatch(name)]
    if len(matches) != 1:
        raise ValueError(f"parameter {name!r} matched roles {matches}; every tensor needs exactly one role")
    return matches[0]


@dataclass(frozen=True)
class RoleRule:
    init_std: float | None  # None means unit gain (norm weights)
    lr_mult: float  # multiplies the scheduled base LR
    eps: float  # absolute Adam epsilon for the group
    weight_decay: float  # decoupled AdamW coefficient


@dataclass(frozen=True)
class Scaling:
    preset: str
    alpha: float | None
    m_w: float
    m_L: float
    residual_multiplier: float  # on each attention and MLP branch output
    readout_multiplier: float  # on logits, in every forward pass
    attn_scale: float  # numeric softmax(q.k * attn_scale) factor
    rules: dict[str, RoleRule]
    m_B: float = 1.0  # Complete^(d)P batch ratio (1 unless param.base_batch_tokens is set)
    m_D: float = 1.0  # Complete^(d)P token-count ratio
    betas: tuple[float, float] = (0.9, 0.95)  # after the (1 - beta) x m_B/m_D rule
    # optim.name = "adam_h": LR multiplier of each hyperball role (a relative step, so no width factor; see hyperball_mults)
    hyperball_lr_mult: dict | None = None


def attention_scale(cfg: RunConfig) -> float:
    m = cfg.model
    return {
        "inv_head_dim": 1.0 / m.head_dim,  # [S3] model.py: 1 / k.size(-1)
        "inv_sqrt_head_dim": 1.0 / math.sqrt(m.head_dim),  # standard transformer
        "inv_width": 1.0 / m.width,  # literal reading of [S1] Sec. 3 "Q^T K / N"
    }[m.attn_scale]


def scaling_for(cfg: RunConfig) -> Scaling:
    """Map (preset, width, depth) to every multiplier. Columns follow [S1] Table 1."""
    p, o = cfg.param, cfg.optim
    preset = "sp_paper" if p.preset == "standard" else p.preset
    m_w = cfg.model.width / p.base_width
    # Depth counts residual blocks applied per forward pass: a looped model applies its
    # shared blocks loop_count times, and the branch multiplier must control that whole sum.
    m_L = cfg.model.depth * cfg.model.loop_count / p.base_depth

    # sp_paper: Table 1 SP column. mup: Table 1 muP column, with no depth factor at all
    # (not alpha=0 plugged into the depth formula). The other presets: alpha column.
    width_scaled = preset != "sp_paper"
    depth_scaled = preset in ("depth_mup_adamw", "completep", "alpha_family", "complete_d_p")
    w = m_w if width_scaled else 1.0
    depth_lr = m_L ** (p.alpha - 1.0) if depth_scaled else 1.0  # Table 1 "Hidden LR", Eq. 38
    branch = m_L ** (-p.alpha) if depth_scaled else 1.0  # Table 1 "MHA/MLP Residual"
    # independent depth decay: lambda / depth_lr keeps the product of the hidden LR and decay depth-free
    depth_wd = {"coupled": 1.0, "independent": 1.0 / depth_lr, "relative": depth_lr}[p.depth_weight_decay]

    eps_block = o.eps / w * branch  # Table 1 "AdamW eps (Residual blocks)", Eq. 40
    eps_io = o.eps / w  # Table 1 "AdamW eps (Emb. & Unemb.)", Eq. 40
    rules = {
        "embedding": RoleRule(p.init_std, 1.0, eps_io, o.embedding_weight_decay),
        "block_norm": RoleRule(None, depth_lr, eps_block, 0.0),  # "Pre-LN LR"
        "hidden_matrix": RoleRule(p.init_std / math.sqrt(w), depth_lr / w, eps_block, o.weight_decay * w * depth_wd),
        "final_norm": RoleRule(None, 1.0, eps_io, 0.0),  # grouped with output, as in [S3]
        "readout": RoleRule(p.init_std, 1.0, eps_io, o.readout_weight_decay),
    }
    readout_multiplier = 1.0 / w  # Table 1 "Unemb. Fwd."
    if preset == "complete_d_p":
        # [S5] Mlodozeniec et al. 2512.22382 Table 1: no unembedding forward factor; instead init variance m_N^-2,
        # LR m_N^-1, weight decay lambda m_N; "Output weights/biases/norms" AdamW eps unscaled (B.3).
        rules["readout"] = RoleRule(p.init_std / w, 1.0 / w, o.eps, o.readout_weight_decay * w)
        rules["final_norm"] = RoleRule(None, 1.0, o.eps, 0.0)
        readout_multiplier = 1.0
    if cfg.model.qk_norm:
        # [S5] Table 1 and App. B.1: QK-norm gains are shared across heads, so their gradient is O(1) in width: LR as the
        # hidden norms (m_L^(alpha-1)), AdamW eps m_L^-alpha with no width factor; no weight decay on norms.
        rules["qk_norm"] = RoleRule(None, depth_lr, o.eps * branch, 0.0)
    m_B = m_D = 1.0
    betas = (o.beta1, o.beta2)
    if p.base_batch_tokens is not None:
        # [S5] Table 1, right column (SDE rules, Sec. 2.2-2.3): every LR and weight decay x sqrt(m_B/m_D), every AdamW
        # eps x sqrt(m_D/m_B), (1 - beta) x m_B/m_D. Iterations are m_D/m_B times the base's by construction.
        m_B = cfg.global_batch_tokens / p.base_batch_tokens
        m_D = cfg.train.train_tokens / p.base_train_tokens
        k = math.sqrt(m_B / m_D)
        rules = {role: RoleRule(r.init_std, r.lr_mult * k, r.eps / k, r.weight_decay * k) for role, r in rules.items()}
        betas = tuple(1.0 - (1.0 - b) * m_B / m_D for b in betas)
        if not all(0.0 <= b < 1.0 for b in betas):
            raise ValueError(f"(1 - beta) x m_B/m_D leaves [0, 1): betas {betas}")
    hb = hyperball_mults(cfg, depth_lr, math.sqrt(m_B / m_D)) if o.name == "adam_h" else None
    return Scaling(
        preset=p.preset,
        alpha=p.alpha,
        m_w=m_w,
        m_L=m_L,
        residual_multiplier=branch,
        readout_multiplier=readout_multiplier,
        attn_scale=attention_scale(cfg),
        rules=rules,
        m_B=m_B,
        m_D=m_D,
        betas=betas,
        hyperball_lr_mult=hb,
    )


def hyperball_mults(cfg: RunConfig, depth_lr: float, sde: float) -> dict[str, float]:
    """LR multipliers of the hyperball roles (docs/hyperball.tex, Sec. 3). The hyperball LR is the relative step
    ||W_{t+1} - W_t||_F / ||W_t||_F, so:
      - width: no factor. The radius ||W_0||_F already carries the init scale, and Delphi (Open Athena 2026) and HyperP
        (Ren et al. arXiv:2603.28743, Thm 2) drop the 1/m_w of muP's Adam LR for that reason.
      - depth: m_L^(alpha - 1) on the residual-branch matrices, the hidden LR factor of depth-muP / CompleteP. HyperP
        Thm 3: eta_l = O(1 / (L alpha_L)) with branch multiplier alpha_L = m_L^-alpha. The readout is outside the
        branches: no depth factor.
      - batch / horizon: the Complete^(d)P SDE factor sqrt(m_B / m_D) when param.base_batch_tokens is set (Delphi uses
        sqrt(B / B0) on the projections), 1 otherwise."""
    mults = {"hidden_matrix": depth_lr * sde}
    if cfg.optim.hyperball_readout:
        mults["readout"] = sde
    return mults


@torch.no_grad()
def init_parameters(model: nn.Module, scaling: Scaling) -> None:
    """The only initialization the model receives: one draw per tensor, in name order."""
    for name, p in model.named_parameters():
        rule = scaling.rules[role_of(name)]
        if rule.init_std is None:
            p.fill_(0.0 if name.endswith(".bias") else 1.0)  # norm gains 1, norm biases 0
        else:
            p.normal_(0.0, rule.init_std)


def forward_multiplier(name: str, scaling: Scaling) -> float:
    """The scalar applied to this tensor's output in the forward pass."""
    if name == "readout.weight":
        return scaling.readout_multiplier
    if name.endswith(("attn.w_out", "mlp.w_down")):
        return scaling.residual_multiplier
    return 1.0


def packed_slices(name: str, shape: tuple[int, ...]) -> dict[str, list[int]] | None:
    if name.endswith("attn.w_qkv"):
        n = shape[0] // 3
        return {"q": [0, n], "k": [n, 2 * n], "v": [2 * n, 3 * n]}
    if name.endswith("mlp.w_gate_up"):
        n = shape[0] // 2
        return {"gate": [0, n], "up": [n, 2 * n]}
    return None


def parameterization_report(model: nn.Module, cfg: RunConfig) -> dict:
    """Per-tensor roles and multipliers plus unique parameter counts; saved with each checkpoint."""
    scaling = scaling_for(cfg)
    rows, seen = [], set()
    counts = {"total": 0, "embedding": 0, "readout": 0, "backbone": 0}
    for name, p in model.named_parameters():
        if id(p) in seen:
            raise ValueError(f"parameter {name} is shared; tied weights are not supported")
        seen.add(id(p))
        role = role_of(name)
        rule = scaling.rules[role]
        rows.append(
            {
                "name": name,
                "shape": list(p.shape),
                "role": role,
                "init_std": rule.init_std,
                "init": "ones" if rule.init_std is None else "normal",
                "forward_multiplier": forward_multiplier(name, scaling),
                "lr_mult": rule.lr_mult,
                "eps": rule.eps,
                "weight_decay": rule.weight_decay,
                "packed_slices": packed_slices(name, tuple(p.shape)),
            }
        )
        n = p.numel()
        counts["total"] += n
        counts[role if role in ("embedding", "readout") else "backbone"] += n
    # loop_count and the gate are reported only when used, so reports saved by earlier runs still match on resume.
    m = cfg.model
    loops = {"loop_count": m.loop_count} if m.loop_count > 1 else {}
    gate = {"attn_gate": m.attn_gate, "attn_gate_position": m.attn_gate_position} if m.attn_gate != "none" else {}
    qk = {"qk_norm": True} if m.qk_norm else {}
    sde = ({"m_B": scaling.m_B, "m_D": scaling.m_D, "betas": list(scaling.betas)}
           if cfg.param.base_batch_tokens is not None else {})
    abl = {k: v for k, v in (("embedding_multiplier", m.embedding_multiplier), ("module_lr_mults", cfg.optim.module_lr_mults))
           if v not in (1.0, None)}
    hb = ({"hyperball_lr": cfg.optim.hyperball_lr or cfg.optim.lr, "hyperball_lr_mult": scaling.hyperball_lr_mult}
          if scaling.hyperball_lr_mult else {})
    return {
        "preset": scaling.preset,
        "alpha": scaling.alpha,
        "base_width": cfg.param.base_width,
        "base_depth": cfg.param.base_depth,
        "width": cfg.model.width,
        "depth": cfg.model.depth,
        **loops,
        **gate,
        **qk,
        **sde,
        **abl,
        **hb,
        "m_w": scaling.m_w,
        "m_L": scaling.m_L,
        "residual_multiplier": scaling.residual_multiplier,
        "readout_multiplier": scaling.readout_multiplier,
        "attn_scale_rule": cfg.model.attn_scale,
        "attn_scale": scaling.attn_scale,
        "adam_eps_base": cfg.optim.eps,
        "norm_eps": cfg.model.norm_eps,
        "rules": {role: asdict(rule) for role, rule in scaling.rules.items()},
        "counts": counts,
        "tensors": rows,
    }


def format_report(report: dict) -> str:
    r = report
    loops = f" x {r['loop_count']} loops" if "loop_count" in r else ""
    gate = f" attn_gate={r['attn_gate']}@{r['attn_gate_position']}" if "attn_gate" in r else ""
    lines = [
        f"preset={r['preset']} alpha={r['alpha']} width={r['width']} depth={r['depth']}{loops}{gate} "
        f"base=({r['base_width']}, {r['base_depth']}) m_w={r['m_w']:g} m_L={r['m_L']:g}",
        f"residual branch multiplier={r['residual_multiplier']:g}  readout multiplier={r['readout_multiplier']:g}  "
        f"attention scale={r['attn_scale']:g} ({r['attn_scale_rule']})",
        f"adam eps base={r['adam_eps_base']:g}  norm eps={r['norm_eps']:g}",
        "",
        f"{'name':34s} {'shape':>12s} {'role':14s} {'init_std':>9s} {'fwd':>7s} {'lr_mult':>8s} {'eps':>9s} {'wd':>7s}",
    ]
    for t in r["tensors"]:
        init = "ones" if t["init_std"] is None else f"{t['init_std']:.5f}"
        shape = "x".join(map(str, t["shape"]))
        lines.append(
            f"{t['name']:34s} {shape:>12s} {t['role']:14s} {init:>9s} {t['forward_multiplier']:7.4f} "
            f"{t['lr_mult']:8.4f} {t['eps']:9.2e} {t['weight_decay']:7.3g}"
        )
        if t["packed_slices"]:
            lines.append(f"{'':34s}   packed rows: {t['packed_slices']}")
    c = r["counts"]
    lines += [
        "",
        f"unique trainable parameters: total={c['total']:,} embedding={c['embedding']:,} "
        f"readout={c['readout']:,} backbone={c['backbone']:,}",
    ]
    return "\n".join(lines)
