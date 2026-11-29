"""AdamW parameter groups by role, and the scalar token-based LR schedule.

Each optimizer group carries an immutable `lr_mult`; the schedule produces one scalar
and every group's lr is set to lr_base * scalar * lr_mult, so group ratios never change.
Muon groups and hyperball groups (optim.name = "adam_h") carry their own base LR in `base_lr`.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .config import RunConfig
from .parameterization import ROLES, Scaling, role_of


def _role_groups(model: nn.Module, scaling: Scaling, cfg: RunConfig, optimizer_name: str) -> list[dict]:
    by_role: dict[str, list[tuple[str, nn.Parameter]]] = {role: [] for role in ROLES}
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            raise ValueError(f"parameter {name} appears twice")
        seen.add(id(p))
        if p.requires_grad:
            by_role[role_of(name)].append((name, p))

    mods = cfg.optim.module_lr_mults
    parts = []  # (role, module, items): hidden matrices split into attention and MLP when module multipliers are set
    for role, items in by_role.items():
        if role == "hidden_matrix" and mods is not None:
            parts += [(role, "attn", [it for it in items if ".attn." in it[0]]),
                      (role, "mlp", [it for it in items if ".attn." not in it[0]])]
        else:
            parts.append((role, {"block_norm": "norms", "qk_norm": "norms", "final_norm": "norms"}.get(role, role), items))
    groups = []
    for role, module, items in parts:
        if not items:
            continue
        rule = scaling.rules[role]
        lr_mult = rule.lr_mult * (mods or {}).get(module, 1.0)
        use_muon = optimizer_name == "muon" and role == "hidden_matrix"
        use_hyperball = optimizer_name == "adam_h" and role in (scaling.hyperball_lr_mult or {})
        if use_hyperball:  # the relative-step multiplier of parameterization.hyperball_mults replaces the AdamW one
            lr_mult = scaling.hyperball_lr_mult[role] * (mods or {}).get(module, 1.0)
        groups.append(
            {
                "params": [p for _, p in items],
                "tensor_names": [n for n, _ in items],
                "role": role,
                "lr_mult": lr_mult,
                "lr": cfg.optim.lr * lr_mult * lr_scale(0, cfg),
                "eps": rule.eps,
                "weight_decay": rule.weight_decay,
                "optimizer": "muon" if use_muon else ("hyperball" if use_hyperball else "adamw"),
                "momentum": cfg.optim.muon_momentum,
                "betas": tuple(scaling.betas),  # (beta1, beta2), after Complete^(d)P's batch/horizon rule if set
            }
        )
    return groups


class MixedMuonAdamW(torch.optim.Optimizer):
    """Muon for hidden matrices and AdamW for all other parameter roles."""

    def __init__(self, groups: list[dict], cfg: RunConfig, device: str):
        super().__init__(groups, {})
        self.cfg = cfg
        self.device = device

    @staticmethod
    def _orthogonalize(update: torch.Tensor) -> torch.Tensor:
        original_shape = update.shape
        if update.ndim > 2:
            update = update.reshape(update.shape[0], -1)
        transposed = update.shape[0] < update.shape[1]
        if transposed:
            update = update.t()
        # Normalize so every singular value is <= 1, then apply the quintic Newton-Schulz
        # iteration (Muon reference coefficients); without this the iteration diverges for
        # large updates and barely moves small singular values.
        update = update / (update.norm() + 1e-7)
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(5):
            gram = update.t() @ update
            update = a * update + update @ (b * gram + c * (gram @ gram))
        if transposed:
            update = update.t()
        return update.reshape(original_shape)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            if group["optimizer"] == "muon":
                momentum = group["momentum"]
                for parameter in group["params"]:
                    if parameter.grad is None:
                        continue
                    state = self.state[parameter]
                    velocity = state.setdefault("momentum_buffer", torch.zeros_like(parameter))
                    velocity.mul_(momentum).add_(parameter.grad)
                    update = self._orthogonalize(velocity)
                    decay = group["weight_decay"]
                    if decay:
                        parameter.mul_(1 - group["lr"] * decay)
                    parameter.add_(update, alpha=-group["lr"])
            else:
                beta1, beta2 = self.cfg.optim.beta1, self.cfg.optim.beta2
                for parameter in group["params"]:
                    if parameter.grad is None:
                        continue
                    state = self.state[parameter]
                    state.setdefault("step", torch.zeros((), device=parameter.device))
                    state.setdefault("exp_avg", torch.zeros_like(parameter))
                    state.setdefault("exp_avg_sq", torch.zeros_like(parameter))
                    state["step"] += 1
                    grad = parameter.grad
                    state["exp_avg"].mul_(beta1).add_(grad, alpha=1 - beta1)
                    state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    bias1 = 1 - beta1 ** state["step"].item()
                    bias2 = 1 - beta2 ** state["step"].item()
                    update = state["exp_avg"] / bias1
                    update = update / (state["exp_avg_sq"] / bias2).sqrt().add_(group["eps"])
                    if group["weight_decay"]:
                        parameter.mul_(1 - group["lr"] * group["weight_decay"])
                    parameter.add_(update, alpha=-group["lr"])
        return loss


def packed_blocks(name: str, shape: tuple[int, ...]) -> int:
    """Number of matrices stacked in one tensor: w_qkv holds q, k, v (3) and w_gate_up holds gate, up (2), each its
    own sphere, as the separate q/k/v and gate/up projections of Marin's models; any other matrix is one block."""
    if name.endswith("attn.w_qkv"):
        return 3
    if name.endswith("mlp.w_gate_up"):
        return 2
    return 1


class HyperballAdamW(torch.optim.Optimizer):
    """AdamH (Wen, Dang, Lyu, Ma, Liang, arXiv:2606.16899, Algorithm 1) on the "hyperball" groups, AdamW elsewhere.

    For each matrix block W (Frobenius radius R = ||W_0||_F, fixed at the first step):
        u      = m_hat / (sqrt(v_hat) + eps)                  Adam direction, bias-corrected moments
        W_tmp  = W - lr * R * u / ||u||_F                     step of length lr * R (lr: a relative step)
        W      = R * W_tmp / ||W_tmp||_F                      back onto the sphere of radius R
    No weight decay on these blocks (on the sphere it is a first-order no-op: Ren et al. arXiv:2603.28743, Cor. 1.1).
    The AdamW groups (embedding, norm gains) are the decoupled AdamW of torch.optim.AdamW, written out.
    Docs: docs/hyperball.tex."""

    TINY = 1e-30  # a zero Adam direction (no gradient yet) gives a zero step, not 0/0

    def __init__(self, groups: list[dict], cfg: RunConfig):
        super().__init__(groups, {})
        self.cfg = cfg

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, eps = group["lr"], group["eps"]
            for parameter, name in zip(group["params"], group["tensor_names"]):
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                    if group["optimizer"] == "hyperball":
                        k = packed_blocks(name, tuple(parameter.shape))
                        state["radius"] = parameter.detach().reshape(k, -1).norm(dim=1).float()  # (k,), R = ||W_0||_F
                state["step"] += 1
                t = state["step"]
                grad = parameter.grad
                state["exp_avg"].mul_(beta1).add_(grad, alpha=1 - beta1)
                state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = (state["exp_avg_sq"] / (1 - beta2 ** t)).sqrt_().add_(eps)
                update = (state["exp_avg"] / (1 - beta1 ** t)).div_(denom)  # u_t
                if group["optimizer"] == "hyperball":
                    radius = state["radius"]
                    k = radius.numel()
                    w = parameter.view(k, -1)
                    u = update.view(k, -1)
                    u_norm = u.norm(dim=1, keepdim=True).clamp_min_(self.TINY)
                    w_tmp = w - (lr * radius.unsqueeze(1)) * (u / u_norm)  # W - eta R u/||u||
                    w.copy_(w_tmp * (radius.unsqueeze(1) / w_tmp.norm(dim=1, keepdim=True)))  # R W_tmp/||W_tmp||
                else:
                    if group["weight_decay"]:
                        parameter.mul_(1 - lr * group["weight_decay"])
                    parameter.add_(update, alpha=-lr)
        return loss


def build_optimizer(model: nn.Module, scaling: Scaling, cfg: RunConfig, device: str) -> torch.optim.Optimizer:
    groups = _role_groups(model, scaling, cfg, cfg.optim.name)
    if cfg.optim.name == "adam_h":
        eta_h = cfg.optim.hyperball_lr or cfg.optim.lr
        for group in groups:
            if group["optimizer"] == "hyperball":
                group["base_lr"] = eta_h * group["lr_mult"]
                group["lr"] = group["base_lr"] * lr_scale(0, cfg)
                group["weight_decay"] = 0.0
        return HyperballAdamW(groups, cfg)
    if cfg.optim.name == "muon":
        for group in groups:
            if group["optimizer"] == "muon":
                group["lr"] = cfg.optim.muon_lr or cfg.optim.lr
                group["base_lr"] = group["lr"]
                group["weight_decay"] = (
                    cfg.optim.muon_weight_decay
                    if cfg.optim.muon_weight_decay is not None
                    else group["weight_decay"]
                )
            else:
                group["lr"] = cfg.optim.lr * group["lr_mult"] * lr_scale(0, cfg)
        return MixedMuonAdamW(groups, cfg, device)
    impl = cfg.optim.impl
    if impl == "auto":
        impl = "fused" if device == "cuda" else "standard"
    kwargs = {"fused": True} if impl == "fused" else {"foreach": impl == "foreach"}
    return torch.optim.AdamW(groups, lr=cfg.optim.lr, betas=tuple(scaling.betas), **kwargs)


def check_groups(optimizer: torch.optim.Optimizer, expected: list[dict]) -> None:
    """After loading optimizer state, its group settings must equal the freshly derived ones."""
    keys = ("role", "tensor_names", "lr_mult", "eps", "weight_decay", "betas")
    got = [{k: g[k] for k in keys} for g in optimizer.param_groups]
    want = [{k: g[k] for k in keys} for g in expected]
    if got != want:
        raise ValueError(f"optimizer groups differ from the configured parameterization:\n{got}\nvs\n{want}")


def lr_scale(tokens_before_step: int, cfg: RunConfig) -> float:
    """Scalar in [0, 1] for the update that starts after `tokens_before_step` tokens."""
    o, total, gbt = cfg.optim, cfg.train.train_tokens, cfg.global_batch_tokens
    if o.warmup_tokens > 0 and tokens_before_step < o.warmup_tokens:
        return min(1.0, (tokens_before_step + gbt) / o.warmup_tokens)
    if o.decay == "constant":
        return 1.0
    progress = (tokens_before_step - o.warmup_tokens) / max(1, total - o.warmup_tokens)
    floor = o.min_lr_ratio
    if o.decay == "cosine":  # half cosine from 1 to min_lr_ratio over the post-warmup steps
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
    if o.decay == "wsd":  # warmup-stable-decay: constant, then linear to min_lr_ratio over the last decay_fraction
        start = 1.0 - o.decay_fraction
        return 1.0 if progress < start else 1.0 - (1.0 - floor) * (progress - start) / o.decay_fraction
    return 1.0 - (1.0 - floor) * progress


def set_lr(optimizer: torch.optim.Optimizer, base_lr: float, scale: float) -> None:
    for group in optimizer.param_groups:
        if group.get("optimizer") in ("muon", "hyperball"):
            group["lr"] = group.get("base_lr", group["lr"]) * scale
        else:
            group["lr"] = base_lr * scale * group["lr_mult"]
