"""Self-speculative decoding: a layer-skipping sub-network of the model drafts, the full model verifies.

The draft applies only some positions of the applied stack (`Transformer.forward(layers=...)`), optionally with
its branches rescaled by applied / kept. Every cycle drafts `n_draft` tokens with it, runs the full model once on
all of them, and keeps the longest accepted prefix plus one token from the full model:

- greedy (temperature 0): a draft token is accepted when it is the full model's argmax, so the output equals
  greedy decoding with the full model;
- sampling: token x ~ q is accepted with probability min(1, p(x)/q(x)), and on rejection a token is drawn from
  max(p - q, 0) normalized (Leviathan et al. 2023, Chen et al. 2023). The output is distributed exactly as
  sampling from the full model. The acceptance probability of one token is sum_x min(p, q) = 1 - TV(p, q).

There is no KV cache: every forward recomputes the whole sequence, so token counts and acceptance are exact but
wall-clock time is not meaningful. `cost` counts forwards in units of one full-model decode step, assuming a KV
cache, a draft step costing len(layers) / applied of a full step, and a verification pass costing one step.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from . import checkpoint as ckpt
from .config import from_dict, validate
from .data import fixed_windows
from .model import Transformer, lm_loss
from .probe import _model


def applied_count(model: Transformer) -> int:
    return len(model.applied_blocks())


def parse_layers(spec: str, applied: int) -> list[int]:
    """Positions of the applied stack kept by a draft.

    `all`; `stride:s` (positions 0, s, 2s, ...); `stride:s@k` (the first k positions, then every s-th: k, k+s, ...;
    k may be a fraction of the applied depth, e.g. `stride:2@0.25`); `first:k` (early exit after k blocks);
    `skip:i,j` (all but i, j); or an explicit comma-separated list such as `0,1,2,7`.
    """
    kind, _, arg = spec.partition(":")
    if spec == "all":
        layers = list(range(applied))
    elif kind == "stride":
        step, _, after = arg.partition("@")
        dense = 0 if not after else round(float(after) * applied) if "." in after else int(after)
        layers = list(range(min(dense, applied))) + list(range(dense, applied, int(step)))
    elif kind == "first":
        layers = list(range(int(arg)))
    elif kind == "skip":
        skipped = {int(i) for i in arg.split(",")}
        layers = [p for p in range(applied) if p not in skipped]
    else:
        layers = [int(i) for i in spec.split(",")]
    if not layers or any(not 0 <= p < applied for p in layers):
        raise ValueError(f"draft {spec!r} must keep at least one of the positions 0..{applied - 1}")
    return layers


def default_drafts(applied: int) -> list[str]:
    """The full model, uniform thinning (stride 2-4), stride 2 after a dense first 1/4 or 1/2, and early exit at
    1/4, 1/2 and 3/4 of the applied stack."""
    strides = [f"stride:{s}" for s in (2, 3, 4) if s < applied]
    after = [f"stride:2@{k}" for k in sorted({applied // 4, applied // 2}) if 0 < k < applied - 1]
    exits = sorted({f"first:{k}" for k in (applied // 4, applied // 2, 3 * applied // 4) if 0 < k < applied},
                   key=lambda s: int(s.split(":")[1]))
    return ["all", *strides, *after, *exits]


def draft_scale(layers: list[int], applied: int, rescale: bool) -> float:
    return applied / len(layers) if rescale else 1.0


def _probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return F.softmax(logits.float() / temperature, dim=-1)


@torch.no_grad()
def draft_quality(model: Transformer, x: torch.Tensor, y: torch.Tensor, layers: list[int], branch_scale: float,
                  temperature: float = 1.0, full_logits: torch.Tensor | None = None) -> dict:
    """Teacher-forced agreement of the draft with the full model on fixed windows.

    `accept` is the mean of sum_x min(p, q): the expected acceptance of one drafted token with speculative sampling
    at this temperature, given the true prefix. `greedy_agree` is the fraction of positions with the same argmax.
    """
    full = model(x) if full_logits is None else full_logits
    draft = model(x, layers=layers, branch_scale=branch_scale)
    p, q = _probs(full, temperature), _probs(draft, temperature)
    log_ratio = torch.log(p.clamp_min(1e-30)) - torch.log(q.clamp_min(1e-30))
    return {
        "accept": torch.minimum(p, q).sum(-1).mean().item(),
        "greedy_agree": (full.argmax(-1) == draft.argmax(-1)).float().mean().item(),
        "kl_full_draft": (p * log_ratio).sum(-1).mean().item(),
        "loss_full": lm_loss(full, y).item(),
        "loss_draft": lm_loss(draft, y).item(),
    }


def accept_or_resample(p: torch.Tensor, q: torch.Tensor, token: int, generator: torch.Generator) -> tuple[bool, int]:
    """One speculative-sampling decision for a draft token drawn from q; returns (accepted, emitted token)."""
    if torch.rand((), generator=generator).item() < min(1.0, (p[token] / q[token]).item()):
        return True, token
    residual = (p - q).clamp_min(0.0)
    residual = p if residual.sum() <= 0 else residual / residual.sum()
    return False, int(torch.multinomial(residual, 1, generator=generator))


def _pick(probs: torch.Tensor, greedy: bool, generator: torch.Generator) -> int:
    return int(probs.argmax()) if greedy else int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def generate(model: Transformer, prompt: torch.Tensor, new_tokens: int, temperature: float,
             generator: torch.Generator, top_k: int | None = None, eos_id: int | None = None) -> torch.Tensor:
    """Plain autoregressive decoding with the full model (the reference speculative decoding must reproduce).

    `top_k` samples among the k most likely tokens; decoding stops after `eos_id` if given.
    """
    seq = prompt
    for _ in range(new_tokens):
        p = _probs(model(seq)[0, -1], max(temperature, 1e-6)).cpu()  # the generator lives on the CPU
        if top_k is not None:
            p = torch.zeros_like(p).scatter(0, *reversed(p.topk(top_k)))
            p /= p.sum()
        token = _pick(p, temperature == 0, generator)
        seq = torch.cat([seq, seq.new_tensor([[token]])], dim=1)
        if token == eos_id:
            break
    return seq


@torch.no_grad()
def speculative_generate(model: Transformer, prompt: torch.Tensor, new_tokens: int, layers: list[int],
                         n_draft: int, temperature: float, branch_scale: float,
                         generator: torch.Generator) -> tuple[torch.Tensor, dict]:
    """Decode `new_tokens` after `prompt` (shape (1, T)); returns the sequence and the cycle statistics."""
    if prompt.shape[1] + new_tokens > model.cfg.context_length:
        raise ValueError("prompt + new tokens exceed the context length")
    greedy, t = temperature == 0, max(temperature, 1e-6)
    seq, start = prompt, prompt.shape[1]
    stats = {"cycles": 0, "drafted": 0, "tested": 0, "accepted": 0, "draft_forwards": 0, "full_forwards": 0}
    while seq.shape[1] - start < new_tokens:
        k = min(n_draft, new_tokens - (seq.shape[1] - start) - 1)  # a cycle emits at most k + 1 tokens
        draft, qs = seq, []
        for _ in range(k):
            q = _probs(model(draft, layers=layers, branch_scale=branch_scale)[0, -1], t).cpu()
            qs.append(q)
            draft = torch.cat([draft, seq.new_tensor([[_pick(q, greedy, generator)]])], dim=1)
        ps = _probs(model(draft)[0, seq.shape[1] - 1:], t).cpu()  # k + 1 next-token distributions
        n_ok, emitted = 0, None
        for i in range(k):
            token = int(draft[0, seq.shape[1] + i])
            if greedy:
                ok, out = token == int(ps[i].argmax()), int(ps[i].argmax())
            else:
                ok, out = accept_or_resample(ps[i], qs[i], token, generator)
            if not ok:
                emitted = out
                break
            n_ok += 1
        if emitted is None:
            emitted = _pick(ps[k], greedy, generator)
        seq = torch.cat([draft[:, : seq.shape[1] + n_ok], seq.new_tensor([[emitted]])], dim=1)
        stats["cycles"] += 1
        stats["drafted"] += k
        stats["tested"] += n_ok + (n_ok < k)  # drafts after the first rejection are never verified
        stats["accepted"] += n_ok
        stats["draft_forwards"] += k
        stats["full_forwards"] += 1
    return seq, stats


def _summary(stats: dict, generated: int, kept: int, applied: int) -> dict:
    """`acceptance` is per verified draft token (comparable with the teacher-forced 1 - TV); a cycle of k drafts
    accepts about sum_{i<=k} acceptance^i of them, reported as `accepted_per_cycle`."""
    cost = stats["full_forwards"] + stats["draft_forwards"] * kept / applied
    return {
        **stats,
        "generated": generated,
        "acceptance": stats["accepted"] / stats["tested"] if stats["tested"] else float("nan"),
        "accepted_per_cycle": stats["accepted"] / stats["cycles"],
        "tokens_per_full_forward": generated / stats["full_forwards"],
        "cost_full_steps": cost,
        "speedup_estimate": generated / cost,
    }


@torch.no_grad()
def speculate_report(run_dir: Path, drafts: list[str] | None = None, n_draft: int = 4, temperature: float = 1.0,
                     rescale: bool = False, prompts: int = 8, prompt_length: int = 64, new_tokens: int = 128,
                     scan: bool = False, seed: int = 0, device: str = "cpu") -> dict:
    """Teacher-forced draft quality on the probe windows, then speculative decoding from val prompts."""
    run_dir = Path(run_dir)
    target = ckpt.latest_full(run_dir)
    payload = ckpt.load(target, "full")
    cfg = from_dict(payload["config"])
    validate(cfg)
    model = _model(cfg, payload["model"]).to(device)
    applied = applied_count(model)

    length = min(cfg.data.probe_length, cfg.model.context_length)
    x, y, _ = fixed_windows(cfg.data.manifest, "val", cfg.data.probe_sequences, length)
    x, y = x.to(device), y.to(device)
    full_logits = model(x)

    def quality(layers: list[int]) -> dict:
        return draft_quality(model, x, y, layers, draft_scale(layers, applied, rescale), temperature or 1.0, full_logits)

    rows = []
    starts, _, _ = fixed_windows(cfg.data.manifest, "val", prompts, prompt_length)
    for spec in drafts or default_drafts(applied):
        layers = parse_layers(spec, applied)
        scale = draft_scale(layers, applied, rescale)
        generator = torch.Generator().manual_seed(seed)
        total = {"cycles": 0, "drafted": 0, "tested": 0, "accepted": 0, "draft_forwards": 0, "full_forwards": 0}
        for i in range(prompts):
            _, stats = speculative_generate(model, starts[i : i + 1].to(device), new_tokens, layers, n_draft,
                                            temperature, scale, generator)
            total = {key: total[key] + stats[key] for key in total}
        rows.append({"draft": spec, "layers": layers, "kept_fraction": len(layers) / applied, "branch_scale": scale,
                     "teacher_forced": quality(layers),
                     "decoding": _summary(total, prompts * new_tokens, len(layers), applied)})
        d = rows[-1]["decoding"]
        print(f"{spec:>14}  keep {len(layers):2d}/{applied}  accept {d['acceptance']:.3f}  "
              f"tokens/full {d['tokens_per_full_forward']:.2f}  speedup~{d['speedup_estimate']:.2f}  "
              f"teacher-forced accept {rows[-1]['teacher_forced']['accept']:.3f}", flush=True)

    skip_one = [{"position": p, **quality([q for q in range(applied) if q != p])} for p in range(applied)] if scan else []
    report = {
        "run_id": payload["run_id"], "target": str(target), "step": payload["step"], "tokens": payload["tokens"],
        "preset": payload["param_report"]["preset"], "depth": cfg.model.depth, "loop_count": cfg.model.loop_count,
        "applied": applied, "n_draft": n_draft, "temperature": temperature, "rescale": rescale,
        "prompts": prompts, "prompt_length": prompt_length, "new_tokens": new_tokens, "seed": seed,
        "drafts": rows, "skip_one": skip_one,
    }
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    name = f"speculate_step_{payload['step']:08d}_n{n_draft}_t{temperature:g}{'_rescaled' if rescale else ''}.json"
    (out / name).write_text(json.dumps(report, indent=2))
    return report
