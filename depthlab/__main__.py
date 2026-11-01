"""Command entry point: python -m depthlab {prepare,report,budget,train,evaluate,probe} ..."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import checkpoint as ckpt
from . import config as config_mod
from .compute import compute_budget, format_budget
from .data import prepare
from .model import Transformer
from .parameterization import format_report, parameterization_report, scaling_for
from .probe import format_probe, probe_report
from .train import build, evaluate, train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="depthlab")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="tokenize a text corpus into immutable shards + manifest")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--tokenizer", choices=("bytes", "bpe"), default="bytes")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--bpe-train-docs", type=int, default=None, help="train the BPE on the first N training documents only")

    p = sub.add_parser("report", help="print the parameterization report for a config (no training)")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--set", action="append", default=[], metavar="section.key=value")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("budget", help="print parameters, training FLOPs and optimal token counts for a config")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--set", action="append", default=[], metavar="section.key=value")
    p.add_argument("--tokens", type=int, default=None, help="token count to evaluate (default: train.train_tokens)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("train", help="start a run, or resume the latest full checkpoint of a run")
    p.add_argument("--config", type=Path)
    p.add_argument("--set", action="append", default=[], metavar="section.key=value")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-at-step", type=int, default=None)

    p = sub.add_parser("evaluate", help="validation loss of a run's latest full checkpoint")
    p.add_argument("--run-dir", type=Path, required=True)

    p = sub.add_parser("probe", help="drift probe report: latest checkpoint vs initialization")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--reference", default="init")

    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(prepare(
            args.source, args.out, args.val_every, args.max_docs,
            args.tokenizer, args.vocab_size, args.min_frequency, args.bpe_train_docs,
        )["splits"], indent=2))
    elif args.command == "report":
        cfg = config_mod.load(args.config, args.set)
        with torch.device("meta"):  # shapes and names only; no memory, no initialization
            model = Transformer(cfg.model, scaling_for(cfg))
        report = parameterization_report(model, cfg)
        print(json.dumps(report, indent=2) if args.json else format_report(report))
    elif args.command == "budget":
        budget = compute_budget(config_mod.load(args.config, args.set), args.tokens)
        print(json.dumps(budget, indent=2) if args.json else format_budget(budget))
    elif args.command == "train":
        if args.resume:
            if args.config or args.set:
                parser.error("--resume uses the run's saved config; a changed config is a fork, not a resume")
            print(json.dumps(train(None, args.run_dir, resume=True, stop_at_step=args.stop_at_step)))
        else:
            if not args.config:
                parser.error("--config is required for a new run")
            cfg = config_mod.load(args.config, args.set)
            print(json.dumps(train(cfg, args.run_dir, overrides=args.set, stop_at_step=args.stop_at_step)))
    elif args.command == "evaluate":
        payload = ckpt.load(ckpt.latest_full(args.run_dir), "full")
        cfg = config_mod.from_dict(payload["config"])
        config_mod.validate(cfg)
        model, _, _ = build(cfg, cfg.train.device)
        model.load_state_dict(payload["model"], strict=True)
        print(json.dumps({"step": payload["step"], "tokens": payload["tokens"], **evaluate(model, cfg)}))
    elif args.command == "probe":
        report = probe_report(args.run_dir, reference=args.reference)
        print(format_probe(report))


if __name__ == "__main__":
    main()
