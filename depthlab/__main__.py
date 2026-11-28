"""Command entry point: python -m depthlab {prepare,report,budget,train,evaluate,probe,layers,weights,speculate,plot} ..."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import checkpoint as ckpt
from . import config as config_mod
from .compute import compute_budget, format_budget
from .data import prepare
from .model import build_model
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
    p.add_argument("--tokenizer", choices=("bytes", "bpe", "gpt2"), default="bytes")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--bpe-train-docs", type=int, default=None, help="train the BPE on the first N training documents only")
    p.add_argument("--gpt2-dir", type=Path, default=Path("assets/tokenizers/gpt2"),
                   help="GPT-2's vocab.json and merges.txt (gpt2 tokenizer, cut to --vocab-size)")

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

    p = sub.add_parser("layers", help="activation norms and per-layer contributions (Csordas et al. Fig. 2), trained and init")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("weights", help="similarity of weights, weight updates and block functions across depth")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--function-sequences", type=int, default=4, help="probe windows for the block-function comparison")
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("speculate", help="self-speculative decoding with a layer-skipping draft of the same model")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--draft", action="append", default=None, metavar="SPEC",
                   help="kept positions: all | stride:S | stride:S@K (first K dense, then every S-th; K may be a "
                        "fraction such as 0.25) | first:K | skip:I,J | I,J,K (repeatable; default: all, stride:2-4, "
                        "stride:2@L/4, stride:2@L/2, first:L/4, L/2, 3L/4)")
    p.add_argument("--n-draft", type=int, default=4, help="drafted tokens per full-model verification")
    p.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    p.add_argument("--rescale", action="store_true", help="multiply the draft's branches by applied / kept")
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--prompt-length", type=int, default=64)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--scan", action="store_true", help="also skip each layer alone (teacher-forced)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("sample", help="text continuations of prompts by the latest checkpoint")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--prompt", action="append", default=None, help="repeatable; default: a few generic prompts")
    p.add_argument("--new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    p.add_argument("--top-k", type=int, default=50, help="0 = no truncation")
    p.add_argument("--samples", type=int, default=2, help="continuations per prompt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("plot", help="figures from the saved layers/weights/speculate reports (needs matplotlib)")
    p.add_argument("--run-dir", type=Path, action="append", required=True, help="repeat to compare runs")
    p.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(prepare(
            args.source, args.out, args.val_every, args.max_docs,
            args.tokenizer, args.vocab_size, args.min_frequency, args.bpe_train_docs, args.gpt2_dir,
        )["splits"], indent=2))
    elif args.command == "report":
        cfg = config_mod.load(args.config, args.set)
        with torch.device("meta"):  # shapes and names only; no memory, no initialization
            model = build_model(cfg.model, scaling_for(cfg))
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
    elif args.command == "layers":
        from .layers import format_layers, layers_report

        print(format_layers(layers_report(args.run_dir, args.device)))
    elif args.command == "weights":
        from .weights import format_weights, weights_report

        print(format_weights(weights_report(args.run_dir, args.function_sequences, args.device)))
    elif args.command == "speculate":
        from .speculative import speculate_report

        speculate_report(args.run_dir, args.draft, args.n_draft, args.temperature, args.rescale, args.prompts,
                         args.prompt_length, args.new_tokens, args.scan, args.seed, args.device)
    elif args.command == "sample":
        from .sample import format_samples, sample_report

        print(format_samples(sample_report(args.run_dir, args.prompt, args.new_tokens, args.temperature,
                                           args.top_k or None, args.samples, args.seed, args.device)))
    elif args.command == "plot":
        from .plots import plot_runs

        plot_runs(args.run_dir, args.out)


if __name__ == "__main__":
    main()
