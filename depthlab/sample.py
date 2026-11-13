"""Text written by a run's latest checkpoint: prompts in, sampled continuations out, with the run's own tokenizer."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from . import checkpoint as ckpt
from .config import from_dict, validate
from .data import load_manifest
from .probe import _model
from .speculative import generate

DEFAULT_PROMPTS = ("Once upon a time", "The history of the city", "Scientists have discovered that", "How to")


def load_tokenizer(manifest_path: str | Path):
    """(encode, decode, eos_id) for the dataset's tokenizer: UTF-8 bytes + EOS, or the saved BPE."""
    manifest, _ = load_manifest(manifest_path)
    info = manifest["tokenizer"]
    if info["type"] == "bytes+eos":
        encode = lambda text: list(text.encode("utf-8"))
        decode = lambda ids: bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")
        return encode, decode, info["eos_id"]
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(manifest_path).parent / info["file"]))
    return (lambda text: tokenizer.encode(text).ids), tokenizer.decode, info["eos_id"]


@torch.no_grad()
def sample_report(run_dir: Path, prompts: list[str] | None = None, new_tokens: int = 200, temperature: float = 0.8,
                  top_k: int | None = 50, samples: int = 2, seed: int = 0, device: str = "cpu") -> dict:
    run_dir = Path(run_dir)
    payload = ckpt.load(ckpt.latest_full(run_dir), "full")
    cfg = from_dict(payload["config"])
    validate(cfg)
    model = _model(cfg, payload["model"]).to(device)
    encode, decode, eos_id = load_tokenizer(cfg.data.manifest)
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for prompt in prompts or DEFAULT_PROMPTS:
        ids = encode(prompt)
        budget = min(new_tokens, cfg.model.context_length - len(ids))
        for _ in range(samples):
            out = generate(model, torch.tensor([ids], device=device), budget, temperature, generator, top_k, eos_id)
            rows.append({"prompt": prompt, "continuation": decode(out[0, len(ids):].tolist())})
    report = {"run_id": payload["run_id"], "step": payload["step"], "tokens": payload["tokens"],
              "name": cfg.logging.name or run_dir.name, "temperature": temperature, "top_k": top_k,
              "new_tokens": new_tokens, "seed": seed, "samples": rows}
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    (out / f"samples_step_{payload['step']:08d}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def format_samples(r: dict) -> str:
    lines = [f"# {r['name']} step {r['step']} ({r['tokens']:,} tokens), temperature {r['temperature']:g}, top-k {r['top_k']}"]
    for s in r["samples"]:
        lines += ["", f"[{s['prompt']}]{s['continuation']}"]
    return "\n".join(lines) + "\n"
