"""Per-module training statistics for W&B and metrics.jsonl (train.log_module_stats = N: every N optimizer steps; 0 = off).

Groups: embedding, readout, block and final norms, QK-norm gains, and the hidden matrices split by kind
(attn_qkv, attn_out, mlp_in, mlp_out). For every group, at a logged step:
  grad_norm   Frobenius norm of the gradient that the optimizer step uses (after unscaling and clipping);
  w_rms       RMS of the weights after the step;
  upd_ratio   ||W_after - W_before|| / ||W_before||: the relative size of that step's update (the quantity weight
              decay equilibrates to sqrt(2 eta lambda), Kosson et al.; the parametrization sets its depth scaling);
  disp_init   ||W - W_0|| / ||W_0||: how far the group has moved from its initialization so far.
For the hidden kinds the same three ratios are also given at the first, middle and last block ("_first", "_mid",
"_last"), which shows a depth profile without one key per block.

Reads parameters and gradients only: it does not touch the RNG, the data cursor or the optimizer, so a run with the
monitor on trains bitwise like the same run with it off. Memory: one copy of the weights (the initialization) plus,
at logged steps only, a second one (the weights before the step).
"""

from __future__ import annotations

import re

import torch

_HIDDEN = (
    (re.compile(r"blocks\.(\d+)\.attn\.w_qkv"), "attn_qkv"),
    (re.compile(r"blocks\.(\d+)\.attn\.(w_out|w_gate)"), "attn_out"),
    (re.compile(r"blocks\.(\d+)\.mlp\.w_gate_up"), "mlp_in"),
    (re.compile(r"blocks\.(\d+)\.mlp\.w_down"), "mlp_out"),
)
_OTHER = (
    (re.compile(r"embedding\.weight"), "embedding"),
    (re.compile(r"readout\.weight"), "readout"),
    (re.compile(r"blocks\.\d+\.(attn_norm|mlp_norm)\..*"), "block_norm"),
    (re.compile(r"blocks\.\d+\.attn\.(q_norm|k_norm)\..*"), "qk_norm"),
    (re.compile(r"final_norm\..*"), "final_norm"),
)


def group_of(name: str) -> tuple[str, int | None]:
    for pattern, group in _HIDDEN:
        m = pattern.fullmatch(name)
        if m:
            return group, int(m.group(1))
    for pattern, group in _OTHER:
        if pattern.fullmatch(name):
            return group, None
    return "other", None


class ModuleMonitor:
    def __init__(self, model: torch.nn.Module, interval: int, init_state: dict | None = None):
        self.interval = interval
        self.named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.groups = {n: group_of(n) for n, _ in self.named}
        depths = [b for g, b in self.groups.values() if b is not None]
        self.n_blocks = (max(depths) + 1) if depths else 0
        src = init_state if init_state is not None else {n: p for n, p in self.named}
        self.init = {n: src[n].detach().to(p.device, torch.float32).clone() for n, p in self.named}
        self._before: dict | None = None
        self._grad: dict | None = None

    def due(self, next_step: int) -> bool:
        return self.interval > 0 and next_step % self.interval == 0

    @torch.no_grad()
    def before_step(self) -> None:
        self._grad = {n: float(p.grad.float().pow(2).sum()) if p.grad is not None else 0.0 for n, p in self.named}
        self._before = {n: p.detach().float().clone() for n, p in self.named}

    @torch.no_grad()
    def after_step(self, step: int) -> dict:
        acc: dict = {}  # (group, block or None) -> sums
        for n, p in self.named:
            w = p.detach().float()
            g, b = self.groups[n]
            s = {"g2": self._grad[n], "w2": float(w.pow(2).sum()), "n": w.numel(),
                 "u2": float((w - self._before[n]).pow(2).sum()), "b2": float(self._before[n].pow(2).sum()),
                 "d2": float((w - self.init[n]).pow(2).sum()), "i2": float(self.init[n].pow(2).sum())}
            for key in ((g, None), (g, b)) if b is not None else ((g, None),):
                t = acc.setdefault(key, dict.fromkeys(s, 0.0))
                for k, v in s.items():
                    t[k] += v
        self._before = self._grad = None
        rec = {"event": "monitor", "step": step}

        def ratios(t):
            return {"upd_ratio": (t["u2"] / t["b2"]) ** 0.5 if t["b2"] else 0.0,
                    "disp_init": (t["d2"] / t["i2"]) ** 0.5 if t["i2"] else 0.0}

        for (g, b), t in acc.items():
            if b is None:
                rec[f"mon/{g}/grad_norm"] = t["g2"] ** 0.5
                rec[f"mon/{g}/w_rms"] = (t["w2"] / t["n"]) ** 0.5
                for k, v in ratios(t).items():
                    rec[f"mon/{g}/{k}"] = v
        if self.n_blocks:
            picks = {"first": 0, "mid": self.n_blocks // 2, "last": self.n_blocks - 1}
            for g in {g for g, b in acc if b is not None}:
                for tag, b in picks.items():
                    if (g, b) in acc:
                        for k, v in ratios(acc[(g, b)]).items():
                            rec[f"mon/{g}/{k}_{tag}"] = v
        hidden = [t for (g, b), t in acc.items() if b is None and g in {h for _, h in _HIDDEN}]
        if hidden:
            tot = {k: sum(t[k] for t in hidden) for k in hidden[0]}
            rec["mon/hidden/grad_norm"] = tot["g2"] ** 0.5
            for k, v in ratios(tot).items():
                rec[f"mon/hidden/{k}"] = v
        return rec
