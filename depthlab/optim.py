"""AdamW parameter groups by role, and the scalar token-based LR schedule.

Each optimizer group carries an immutable `lr_mult`; the schedule produces one scalar
and every group's lr is set to lr_base * scalar * lr_mult, so group ratios never change.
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
        groups.append(
            {
                "params": [p for _, p in items],
                "tensor_names": [n for n, _ in items],
                "role": role,
                "lr_mult": lr_mult,
                "lr": cfg.optim.lr * lr_mult * lr_scale(0, cfg),
                "eps": rule.eps,
                "weight_decay": rule.weight_decay,
                "optimizer": "muon" if use_muon else "adamw",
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


def build_optimizer(model: nn.Module, scaling: Scaling, cfg: RunConfig, device: str) -> torch.optim.Optimizer:
    if cfg.optim.name == "adam_h":
        raise ValueError("optimizer 'adam_h' is reserved until its exact update rule is configured; use 'adamw' or 'muon'")
    groups = _role_groups(model, scaling, cfg, cfg.optim.name)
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
        if group.get("optimizer") == "muon":
            group["lr"] = group.get("base_lr", group["lr"]) * scale
        else:
            group["lr"] = base_lr * scale * group["lr_mult"]
