"""cluster/seed_xfer.py (seed variance of LR transfer on Jean-Zay) and its analysis, on synthetic data."""

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from depthlab.config import from_dict, validate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
import hp_transfer as hx  # noqa: E402
import seed_xfer as sx  # noqa: E402
import seed_xfer_analysis as sa  # noqa: E402


def cfg(r):
    c = from_dict(copy.deepcopy(r["raw"]))
    validate(c)
    return c


def test_depth_stage_design():
    runs = sx.design("sx_depth", reuse=False)
    assert len(runs) == 4 * 2 * 16 * len(sx.K_DEPTH)
    assert len({r["name"] for r in runs}) == len(runs)
    assert {r["depth"] for r in runs} == {8, 16, 24, 32} and {r["seed"] for r in runs} == set(range(16))
    lrs = sorted({round(r["lr"], 8) for r in runs})
    assert math.isclose(lrs[0], 5e-3, rel_tol=1e-6) and math.isclose(lrs[-1], 2e-2 * math.sqrt(2), rel_tol=1e-6)
    assert max(lrs) < 3e-2  # below alpha 1's stability edge
    assert {r["seed"] for r in runs[:4 * 6 * 4 * 2]} == {0, 1, 2, 3}  # the first seed block completes first
    # recipe 2 unchanged apart from the evaluation cadence, the project and the run name: the same config as the
    # xfer100m_w512_jz curve of seed 0
    ref = {(r["depth"], tuple(r["alphas"]), round(r["lr"], 8)): r for r in hx.design(cluster="jeanzay")}
    n = 0
    for r in runs:
        c = cfg(r)
        assert (c.model.width, c.model.head_dim, c.model.ffn_dim, c.train.train_tokens) == (512, 64, 1408, hx.TOKENS)
        assert (c.train.precision, c.train.compile, c.logging.mode, c.data.data_seed) == ("bf16_autocast", True, "offline", 0)
        assert c.total_steps // c.train.eval_interval_steps >= sx.N_EVALS
        h = ref.get((r["depth"], (r["alpha"],), round(r["lr"], 8)))
        if h and r["seed"] == 0:
            a, b = copy.deepcopy(r["raw"]), copy.deepcopy(h["raw"])
            for raw in (a, b):
                raw["logging"].update(name=None, project=None)
                raw["train"]["eval_interval_steps"] = None
                raw["train"].pop("log_module_stats", None)
            assert a == b
            n += 1
    assert n > 0


def test_ladder_design():
    runs = sx.design("sx_ladder")
    assert len(runs) == len(sx.HORIZONS) * 2 * 2 * 8 * 5
    for T in sx.HORIZONS:
        for a in (0.5, 1.0):
            g = [r for r in runs if r["raw"]["train"]["train_tokens"] == sx.tokens(T) and r["alpha"] == a]
            ks = sorted({r["lr_k"] for r in g})
            assert len(ks) == 5 and ks == list(range(ks[0], ks[0] + 5))
            if a == 1.0:
                assert max(ks) <= sx.K_CAP_ALPHA1
            # duration rule: the grid moves down as the horizon grows (one sqrt(2) step per doubling)
            assert ks == sx.ladder_ks(T, a)
            c = cfg(g[0])
            assert c.optim.warmup_tokens == sx.tokens(T) // 10 and c.train.train_tokens % sx.STEP == 0
    centre = {T: np.mean(sx.ladder_ks(T, 0.5)) for T in sx.HORIZONS}
    assert centre[25_000_000] > centre[50_000_000] > centre[200_000_000] > centre[400_000_000]


def test_phase2_designs():
    w0 = sx.design("sx_w0")
    assert {cfg(r).model.width for r in w0} == {128, 256, 512, 1024}
    assert {cfg(r).model.head_dim for r in w0} == {64} and len(w0) == 4 * 2 * 2 * 8 * 2
    heads = sx.design("sx_heads")
    assert {(cfg(r).model.head_dim, cfg(r).model.n_heads) for r in heads} == {(32, 16), (128, 4)}
    for r in w0:  # the microbatch fits the memory budget at every width
        c = cfg(r)
        assert sx.memory_gb(r["depth"], c.data.microbatch_sequences, c.model.width, c.model.ffn_dim) <= sx.JZ["memory_gb"]
    if not sx.W0_ANALYSIS.exists():
        with pytest.raises(SystemExit):
            sx.design("sx_width")


def test_write_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(sx, "paths", lambda stage: (tmp_path / stage, Path("runs") / "seed_xfer" / stage))
    monkeypatch.setattr(sx, "ROOT", tmp_path)
    runs = sx.design("sx_heads")[:6]
    m = sx.write("sx_heads", runs)
    assert len(m["runs"]) == 6 and (tmp_path / "sx_heads" / "runs_sx_heads.tsv").read_text().count("\n") == 6
    sx.write("sx_heads", runs)  # identical design: fine
    (tmp_path / "sx_heads" / "pilot_sx_heads.tsv").write_text("x\ty\n")
    sx.write("sx_heads", runs)  # after a pilot submission: still the same design
    (tmp_path / "sx_heads" / "other.json").write_text("{}")
    with pytest.raises(SystemExit):
        sx.write("sx_heads", runs)
    (tmp_path / "sx_heads" / "other.json").unlink()
    with pytest.raises(SystemExit):
        sx.write("sx_heads", runs[:5])


def synthetic(rng, seeds=16, sd_x=0.4, noise=0.002, curv=0.03, centre=-6.4):
    x = centre + np.arange(-2.5, 3, 1) / 2  # 6 LRs half an octave apart
    xs = centre + rng.normal(0, sd_x, seeds)
    Y = np.array([3.5 + curv * (x - v) ** 2 + rng.normal(0, noise, len(x)) for v in xs])
    return x, Y, xs


def test_cell_stats_recovers_the_seed_spread():
    rng = np.random.default_rng(0)
    x, Y, xs = synthetic(rng, seeds=64)
    c = sa.cell_stats(x, Y, np.random.default_rng(1))
    assert abs(c["sd_x_star"] - np.std(xs, ddof=1)) < 0.05
    assert c["sd_x_star_ci"][0] < np.std(xs, ddof=1) < c["sd_x_star_ci"][1]
    assert c["sd_x_star_fit_noise"] < 0.1  # small noise: the spread is the seeds', not the fit's
    assert abs(c["pop_vertex_log2"] - np.mean(xs)) < 0.1
    # slope noise over curvature predicts the optimum variance for these quadratic deviations
    assert 0.5 < c["var_pred_slope_noise"] / np.var(xs, ddof=1) < 2


def test_ladder_fit_and_verdicts():
    T = [25e6, 50e6, 1e8, 2e8, 4e8]
    sd = np.sqrt(1e-4 + 4e-4 * (np.array(T) / 1e8) ** -1.0)
    v, c, beta = sa.ladder_fit(T, sd)
    assert abs(v - 1e-4) < 2e-5 and abs(beta - 1.0) < 0.15
    v0, _, _ = sa.ladder_fit(T, np.sqrt(4e-4 * (np.array(T) / 1e8) ** -1.0))
    assert v0 < 1e-5


def write_runs(tmp_path, stage, rows):
    """Fake manifest + run folders: rows of (alpha, depth, seed, lr, final)."""
    entries = []
    for a, L, s, lr, y in rows:
        name = f"a{a}_L{L}_s{s}_{lr:.3g}"
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"status": "completed"}))
        (d / "metrics.jsonl").write_text("".join(json.dumps({"event": "eval", "step": st, "val_loss": y + 1 / st}) + "\n"
                                                 for st in (10, 20, 30)))
        entries.append({"name": name, "run_dir": str(d), "alpha": a, "depth": L, "seed": s, "lr": lr, "width": 512,
                        "head_dim": 64, "train_tokens": sx.BASE_TOKENS, "steps": 30})
    cdir = tmp_path / "configs" / "seed_xfer" / stage
    cdir.mkdir(parents=True)
    (cdir / "manifest.json").write_text(json.dumps({"stage": stage, "runs": entries}))


def test_depth_analysis_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    rows = []
    for a in (0.5, 1.0):
        for L in (8, 16, 32):
            x, Y, _ = synthetic(rng, seeds=16, centre=-6.4 + (0.3 if a == 0.5 else 0.0) * math.log2(L / 8))
            rows += [(a, L, s, 2 ** x[j], Y[s, j]) for s in range(16) for j in range(len(x))]
    rows.remove(next(r for r in rows if r[:3] == (0.5, 32, 15)))  # one missing run
    write_runs(tmp_path, "sx_depth", rows)
    monkeypatch.setattr(sa, "ROOT", tmp_path)
    monkeypatch.setattr(sa, "BOOT", 200)
    res = sa.analyse_depth(np.random.default_rng(0))
    n = {(c["alpha"], c["depth"]): c["n_seeds"] for c in res["cells"]}
    assert n[(0.5, 8)] == 16 and n[(0.5, 32)] == 15  # the incomplete seed leaves that cell only
    b = {d["alpha"]: d["b"] for d in res["drift"]}
    assert abs(b[1.0]) < 0.15 and 0.15 < b[0.5] < 0.45
    R = {(r["alpha"], r["target"]): r["R"] for r in res["regret_k"]}
    assert R[(1.0, 16)]["1"] >= R[(1.0, 16)]["8"] >= 0
    assert res["spread_time"] and res["seed_conditioned"]


def test_ceremade_depth_stage():
    runs = sx.design("sx_depth_cm")
    assert len(runs) == 2 * 2 * 16 * len(sx.K_DEPTH) and {r["depth"] for r in runs} == {8, 16}
    assert {r["gpu"] for r in runs} == {"a6000"} and sx.klass("sx_depth_cm")["select"] == ["--nodelist=clust12"]
    ref = {(r["depth"], tuple(r["alphas"]), round(r["lr"], 8)): r for r in hx.design() if r["gpu"] == "a6000"}
    for r in runs:  # seed 0 = the A6000 LR-transfer curve, run for run (only the evaluation cadence differs)
        h = ref.get((r["depth"], (r["alpha"],), round(r["lr"], 8)))
        if r["seed"] == 0:
            a, b = copy.deepcopy(r["raw"]), copy.deepcopy(h["raw"])
            for raw in (a, b):
                raw["logging"].update(name=None, project=None)
                raw["train"]["eval_interval_steps"] = None
            assert a == b


def test_epsqk_and_replicate_stages():
    runs = sx.design("sx_epsqk")
    full = 2 * len(sx.EPSQK_DEPTHS) * (len(sx.EPSQK_K[0.5]) + len(sx.EPSQK_K[1.0]))
    assert len(runs) == len(sx.EPSQK_ARMS) * full
    # sx_depth reuses the base arm: seeds 0-1 at depths 8/16/32 on its 6 LRs, both alphas
    depth = sx.design("sx_depth")
    assert len(depth) == len(sx.design("sx_depth", reuse=False)) - 2 * 3 * 2 * len(sx.K_DEPTH)
    base = {r["name"].removesuffix("_base") for r in runs if r["arm"] == "base"}
    assert not ({r["name"] for r in depth} & base)
    for r in runs:
        c = cfg(r)
        arm = sx.EPSQK_ARMS[r["arm"]]
        assert c.optim.eps == arm.get("optim.eps", 1e-8) and c.model.qk_norm == arm.get("model.qk_norm", False)
        assert c.train.train_tokens == hx.TOKENS and c.data.data_seed == 0
    # the base arm is recipe 2 itself: same config as the xfer100m_w512_jz curve (evaluation cadence aside)
    ref = {(r["depth"], tuple(r["alphas"]), round(r["lr"], 8)): r for r in hx.design(cluster="jeanzay")}
    for r in runs:
        h = ref.get((r["depth"], (r["alpha"],), round(r["lr"], 8)))
        if r["arm"] == "base" and r["seed"] == 0 and h:
            a, b = copy.deepcopy(r["raw"]), copy.deepcopy(h["raw"])
            for raw in (a, b):
                raw["logging"].update(name=None, project=None)
                raw["train"]["eval_interval_steps"] = None
                raw["train"].pop("log_module_stats", None)
            assert a == b
    rep = sx.design("sx_depth_rep")
    orig = {r["name"]: r for r in sx.design("sx_depth", reuse=False) if r["seed"] < 4}
    assert len(rep) == len(orig) == 4 * 4 * 2 * len(sx.K_DEPTH)
    for r in rep:  # identical training config, only the W&B name differs
        a, b = copy.deepcopy(r["raw"]), copy.deepcopy(orig[r["name"]]["raw"])
        a["logging"]["name"] = b["logging"]["name"] = None
        assert a == b


def test_wd_stage():
    from depthlab.parameterization import scaling_for

    runs = sx.design("sx_wd")
    n = sum(len(sx.EPSQK_K[a]) * len(sx.EPSQK_DEPTHS) * 2 for _, al in sx.WD_ARMS.values() for a in al)
    assert len(runs) == n and {r["arm"] for r in runs} == set(sx.WD_ARMS)
    for r in runs:
        c = cfg(r)
        h = scaling_for(c).rules["hidden_matrix"]
        mL = r["depth"] / hx.BASE_DEPTH
        eta_lam = h.lr_mult * h.weight_decay / c.optim.weight_decay  # depth and width factors of eta*lambda
        if r["arm"] == "wdind":  # eta*lambda depth-free
            assert math.isclose(eta_lam, 1.0, rel_tol=1e-9)
        if r["arm"] == "wdcoup":  # eta*lambda follows the hidden LR, m_L^(alpha-1)
            assert math.isclose(eta_lam, mL ** (r["alpha"] - 1), rel_tol=1e-9)
        if r["arm"] == "wd025":
            assert c.optim.weight_decay == c.optim.embedding_weight_decay == c.optim.readout_weight_decay == 0.25


def test_decay_free_stages():
    """sx_hyper_cm sweeps the hyperball step eta_H with the AdamW groups at the centre LR; sx_nowd_cm is recipe 2
    with lambda = 0; both decay-free everywhere, seed 0, depths 8-64, both alphas, on the A6000 class."""
    hyper, nowd = sx.design("sx_hyper_cm"), sx.design("sx_nowd_cm")
    assert len(hyper) == 64 and len(nowd) == 48
    for r in hyper + nowd:
        o = r["raw"]["optim"]
        assert o["weight_decay"] == o["embedding_weight_decay"] == o["readout_weight_decay"] == 0.0
        assert r["seed"] == 0 and r["gpu"] == "a6000"
    assert {r["raw"]["optim"]["name"] for r in hyper} == {"adam_h"}
    assert {r["raw"]["optim"]["lr"] for r in hyper} == {sx.CENTER_LR}
    assert all(r["raw"]["optim"]["hyperball_lr"] == r["lr"] for r in hyper)
    top = {a: max(r["lr"] for r in hyper if r["alpha"] == a) for a in (0.5, 1.0)}
    assert top[0.5] == pytest.approx(sx.lr(7)) and top[1.0] == pytest.approx(sx.lr(5))
    assert {r["raw"]["optim"]["name"] for r in nowd} == {"adamw"}
    assert all(r["raw"]["optim"]["lr"] == r["lr"] for r in nowd)
