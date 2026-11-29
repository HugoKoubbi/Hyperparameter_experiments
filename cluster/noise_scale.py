"""Gradient noise scale along training, and the batch at which the gradient SNR equals delta (28 Nov. 2026).

Definitions (McCandlish et al. 2018, App. A). G: the full-data gradient; Sigma_1: the per-token gradient covariance;
a batch of B tokens has E|g_B|^2 = |G|^2 + tr(Sigma_1)/B. Global SNR of a batch: SNR(B) = |G|^2 / (tr(Sigma_1)/B) =
B / B_noise, with B_noise = tr(Sigma_1)/|G|^2. Hence the batch with SNR = delta is B(delta) = delta * B_noise, and our
batch of 64 sequences has SNR = 64 / B_noise (B_noise in sequences of 512 tokens below).

Estimator: from the logged train.log_grad_noise fields (S_b = mean |g_b|^2 over microbatches of b tokens, S_B = mean
|g_B|^2 over full batches of B tokens), as ratio of window means (unbiased |G|^2 and tr Sigma, then their ratio):
  |G|^2 = (B S_B - b S_b) / (B - b),   tr(Sigma_1) = (S_b - S_B) / (1/b - 1/B).
Per module group when the run logged grad_sq_micro/<group> (depthlab since 28 Nov.), else the total only.

  .venv/bin/python cluster/noise_scale.py [RUN_ROOT ...]     # default runs/hp_transfer/batch_depth
  -> results/noise_scale/<root name>.json, printed tables (by token fraction; by train-loss bin)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "noise_scale"
SEQ = 512
FRACTIONS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.0)
LOSS_EDGES = (7.0, 6.0, 5.5, 5.0, 4.75, 4.5, 4.3, 4.15, 4.0, 3.9, 3.8, 3.7)


def rows_of(run: Path) -> list[dict]:
    return [r for r in map(json.loads, (run / "metrics.jsonl").read_text().splitlines())
            if r.get("event") == "train" and "grad_sq_micro" in r]


def groups_of(rows: list[dict]) -> list[str]:
    return sorted({k.split("/", 1)[1] for k in rows[0] if k.startswith("grad_sq_micro/")}) if rows else []


def estimate(rows: list[dict], key: str = "") -> dict | None:
    """|G|^2, tr(Sigma_1) per token, B_noise in sequences, from the rows' window means (weights: steps per row)."""
    if len(rows) < 2:
        return None
    b, B = rows[0]["micro_tokens"], rows[0]["batch_tokens"]
    w = np.array([r["grad_noise_steps"] for r in rows], float)
    sb = np.average([r[f"grad_sq_micro{key}"] for r in rows], weights=w)
    sB = np.average([r[f"grad_sq_full{key}"] for r in rows], weights=w)
    g2, tr = (B * sB - b * sb) / (B - b), (sb - sB) / (1 / b - 1 / B)
    return {"G2": g2, "trSigma": tr, "B_noise_seq": tr / g2 / SEQ if g2 > 0 else float("inf"), "n_rows": len(rows)}


def analyse(run: Path) -> dict:
    rows = rows_of(run)
    T = max(r["tokens"] for r in rows)
    keys = [""] + [f"/{g}" for g in groups_of(rows)]
    by_frac, by_loss = [], []
    for lo, hi in zip(FRACTIONS, FRACTIONS[1:]):
        sel = [r for r in rows if lo * T < r["tokens"] <= hi * T]
        by_frac.append({"frac": (lo + hi) / 2, "loss": float(np.mean([r["loss"] for r in sel])) if sel else None,
                        **{(k[1:] or "total"): estimate(sel, k) for k in keys}})
    head = [r for r in rows if r["tokens"] <= 0.9 * T]  # the LR -> 0 tail settles into the valley: kept apart
    for hi, lo in zip(LOSS_EDGES, LOSS_EDGES[1:]):
        sel = [r for r in head if lo < r["loss"] <= hi]
        by_loss.append({"loss": (hi + lo) / 2, **{(k[1:] or "total"): estimate(sel, k) if len(sel) >= 3 else None
                                                   for k in keys}})
    return {"run": run.name, "micro_tokens": rows[0]["micro_tokens"], "batch_tokens": rows[0]["batch_tokens"],
            "groups": groups_of(rows), "by_fraction": by_frac, "by_loss": by_loss}


def cell(e: dict | None) -> str:
    if not e:
        return "    -"
    return "  inf" if not np.isfinite(e["B_noise_seq"]) else f"{e['B_noise_seq']:5.0f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="*", default=["runs/hp_transfer/batch_depth"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for root in map(Path, args.roots):
        runs = [analyse(d) for d in sorted(root.iterdir()) if (d / "metrics.jsonl").exists() and rows_of(d)]
        (OUT / f"{root.name}.json").write_text(json.dumps({"definition": "B_noise = tr(Sigma_1)/|G|^2 in sequences "
                                                           "of 512; SNR(B) = B/B_noise; B(delta) = delta*B_noise",
                                                           "runs": runs}, indent=1) + "\n")
        print(f"\n{root}: B_noise (sequences) by token fraction; b/B = microbatch/batch sequences")
        print("run".ljust(28), "b/B".ljust(8), " ".join(f"{x['frac']:5.2f}" for x in runs[0]["by_fraction"]))
        for r in runs:
            print(r["run"].ljust(28), f"{r['micro_tokens'] // SEQ}/{r['batch_tokens'] // SEQ}".ljust(8),
                  " ".join(cell(x["total"]) for x in r["by_fraction"]))
        print(f"\n{root}: B_noise (sequences) by train-loss bin (first 90% of tokens)")
        print("run".ljust(28), " ".join(f"{x['loss']:5.2f}" for x in runs[0]["by_loss"]))
        for r in runs:
            print(r["run"].ljust(28), " ".join(cell(x["total"]) for x in r["by_loss"]))
            for g in r["groups"]:
                print(f"  {g}".ljust(28), " ".join(cell(x[g]) for x in r["by_loss"]))
        print(f"-> {(OUT / f'{root.name}.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
