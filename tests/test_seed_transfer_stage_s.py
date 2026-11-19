"""cluster/seed_transfer_stage_s.py: Stage S analysis on a synthetic campaign with known seed variances, run-to-run
noise and GPU bias, written through the real generator (manifest format, run folders, Slurm logs)."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "cluster" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _module("seed_transfer")
S = _module("seed_transfer_stage_s")

CENTERS = {128: 4e-3, 256: 4e-3, 512: 3e-3}
SEEDS = 24
SIGMA_RUN = 0.003  # run-to-run noise
GPU_BIAS = 0.01  # loss added on the "Tesla P4" runs
SHIFT = {16: 0.2, 32: 0.4}  # mean optimum shift from L0 = 8 (log2 LR)


def tau(width):  # sd of the per-seed transfer error: Var ~ W^-1, independent of d_head
    return 0.4 * (width / 128) ** -0.5


def _true_loss(width, head_dim, depth, alpha, seed, x):
    rng = np.random.default_rng([seed, width, head_dim])
    u, offset = rng.normal(0, 0.1), rng.normal(0, 0.02)
    xstar = 0.3 + u
    if depth != 8:
        v = np.random.default_rng([seed, width, head_dim, int(alpha * 100), depth]).normal(0, tau(width))
        xstar += SHIFT[depth] + v
    return 4.0 - 0.1 * math.log2(width / 128) - 0.03 * (depth > 8) + offset + 0.08 * (x - xstar) ** 2


def _write_stage(root, stage, runs, settings, rng, job, skip=(), diverge=(), extra_logs=()):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(st, "ROOT", root)
        mp.setattr(st, "paths", lambda s: (root / "configs" / "seed_transfer" / s, Path("runs/seed_transfer") / s,
                                           root / "results" / "seed_transfer" / s))
        manifest = st.write(stage, runs, settings)
    logs = root / "logs" / "cluster"
    logs.mkdir(parents=True, exist_ok=True)
    for task, e in enumerate(manifest["runs"]):
        if e["name"] in skip:
            continue
        gpu = "Tesla P4" if rng.random() < 0.5 else "Tesla T4"
        d = root / e["run_dir"]
        d.mkdir(parents=True)
        x = math.log2(e["lr_mult"])
        loss = (_true_loss(e["width"], e["head_dim"], e["depth"], e["alphas"][0], e["init_seed"], x)
                + GPU_BIAS * (gpu == "Tesla P4") + rng.normal(0, SIGMA_RUN))
        status = "diverged" if e["name"] in diverge else "completed"
        (d / "status.json").write_text(json.dumps({"status": status, "step": e["steps"]}))
        evals = [{"event": "train", "step": e["steps"], "elapsed_s": 3600.0},
                 {"event": "eval", "step": 250, "val_loss": loss + 1.0}]
        if status == "completed":
            evals.append({"event": "eval", "step": e["steps"], "val_loss": loss})
        (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in evals))
        (logs / f"seedtr_{stage}.{job}_{task}.out").write_text(
            f"task {task}: {e['config']} -> {e['run_dir']}\nnode clust{2 + task % 7} gpu {gpu}\nwandb: ...\n")
    for task, text in extra_logs:
        (logs / f"seedtr_{stage}.{job + 1}_{task}.out").write_text(text)
    return manifest


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    root = tmp_path_factory.mktemp("campaign")
    rng = np.random.default_rng(7)
    var = st.design("var", st.DEFAULT_TOKENS, CENTERS, SEEDS)
    names = [r["name"] for r in var]
    missing, diverged = "W256_h16_a1_L16_s5_x1", "W128_h64_a0.5_L16_s3_x2.83"
    assert missing in names and diverged in names
    # a later resubmission of task 0 found the run finished on another node: that session must not count
    resubmitted = (0, "task 0: x -> y\nnode clust12 gpu NVIDIA A40\nrun already completed: y\n")
    _write_stage(root, "var", var, {"alphas": [0.5, 1.0], "center_lr": {str(k): v for k, v in CENTERS.items()}},
                 rng, 100, skip={missing}, diverge={diverged}, extra_logs=[resubmitted])
    scale = st.design("scale", st.DEFAULT_TOKENS, CENTERS[512])
    # scale ran only depth 32 and the depth-8/16 runs of seed 0: the rest must come from var
    done = {r["name"] for r in scale if "L32" in r["name"] or "_s0_" in r["name"]}
    _write_stage(root, "scale", scale, {"alphas": [0.5, 1.0], "center_lr": CENTERS[512]}, rng, 200,
                 skip={r["name"] for r in scale} - done)
    return root, missing, diverged


def test_fit_rows_minimiser_on_the_interval():
    x = np.log2([2 ** -0.5, 1, 2 ** 0.5, 2, 2 ** 1.5])
    Y = np.stack([(x - 0.4) ** 2, (x - 3.0) ** 2, -(x - 0.5) ** 2 + 0.1 * x, 2 + 0 * x + 1e-9 * x * x])
    C, xs, edge = S.fit_rows(x, Y, x.min(), x.max())
    assert xs[0] == pytest.approx(0.4) and not edge[0]
    assert xs[1] == pytest.approx(x.max()) and edge[1]  # vertex above the grid: the upper end, no extrapolation
    assert xs[2] in (x.min(), x.max()) and edge[2]  # concave: the better end
    assert S.qval(C[2], xs[2]) == pytest.approx(min(S.qval(C[2], x.min()), S.qval(C[2], x.max())))


def test_seed_transfer_definitions_and_noise():
    x = np.log2([2 ** -0.5, 1, 2 ** 0.5, 2, 2 ** 1.5])
    y0, yt = 0.1 * (x - 0.2) ** 2, 0.1 * (x - 0.7) ** 2 + 1
    t = S.seed_transfer(x, y0, yt, None, np.random.default_rng(0))
    assert t["e"] == pytest.approx(0.5) and t["r"] == pytest.approx(0.1 * 0.25)
    assert t["noise_var_e"] is None
    small = S.seed_transfer(x, y0, yt, 1e-5, np.random.default_rng(0), k=500)
    big = S.seed_transfer(x, y0, yt, 1e-2, np.random.default_rng(0), k=500)
    assert small["noise_var_e"] < 1e-6 < big["noise_var_e"]
    yt_div = yt.copy()
    yt_div[-1] = np.inf  # one diverged run: fitted on 4 points
    assert S.seed_transfer(x, y0, yt_div, None, np.random.default_rng(0))["e"] == pytest.approx(0.5)
    yt_missing = yt.copy()
    yt_missing[0] = np.nan  # a run not done yet: no estimate
    assert S.seed_transfer(x, y0, yt_missing, None, np.random.default_rng(0)) is None


def test_log_sessions(tmp_path):
    logs = tmp_path / "logs" / "cluster"
    logs.mkdir(parents=True)
    (logs / "seedtr_var.1_7.out").write_text("task 7: a -> b\nnode clust1 gpu Tesla P4\nstep...\n"
                                             "task 7: a -> b\nnode clust5 gpu Tesla T4\n")  # requeued, appended
    (logs / "seedtr_var.2_7.out").write_text("task 7: a -> b\nnode clust12 gpu X\nrun already completed: b\n")
    (logs / "seedtr_var.1_17.out").write_text("task 17: a -> b\nnode clust3 gpu Tesla T4\n")
    assert S.gpu_from_logs("var", 7, tmp_path) == (["clust1", "clust5"], ["Tesla P4", "Tesla T4"])


def test_var_recovers_the_planted_statistics(campaign):
    root, missing, diverged = campaign
    stats, runs = S.analyse("var", root, n_boot=300, k_noise=300)
    assert stats["status_counts"] == {"completed": SEEDS * 90 + 72 - 2, "diverged": 1, "missing": 1}
    first = next(r for r in runs if r["task"] == 0)
    assert first["gpu"] in ("Tesla P4", "Tesla T4") and first["nodes"] == ["clust2"]

    noise = stats["noise"]
    assert len(noise["pairs"]) == 72
    pooled = noise["pooled"]
    same, other = pooled["same_gpu"], pooled["different_gpu"]
    assert same["n"] + other["n"] == 72
    assert same["sigma_ci"][0] < SIGMA_RUN < same["sigma_ci"][1]
    # a pair on two GPU types also differs by the bias: Var(diff) / 2 = sigma^2 + b^2 / 2
    assert other["sigma_ci"][0] < math.sqrt(SIGMA_RUN**2 + GPU_BIAS**2 / 2) < other["sigma_ci"][1]
    p4_t4 = next(b for b in noise["by_gpu_pair"] if b["gpus"] == ["Tesla P4", "Tesla T4"])
    assert p4_t4["mean_diff"] == pytest.approx(-GPU_BIAS, abs=0.004)  # loss on T4 minus loss on P4
    assert all(c["sigma_source"] == "cell" for c in noise["cells"])

    cells = {(c["width"], c["head_dim"], c["alpha"]): c for c in stats["h10"]}
    assert len(cells) == 12
    assert cells[(256, 16, 1.0)]["n_seeds"] == SEEDS - 1  # the missing run removes seed 5 there only
    assert cells[(128, 64, 0.5)]["n_seeds"] == SEEDS  # the diverged run is fitted on 4 points
    for (W, hd, a), c in cells.items():
        assert c["e_mean"] == pytest.approx(SHIFT[16], abs=0.25)
        assert 0.5 < c["e_sd_corrected"] / tau(W) < 1.6
        assert c["e_var_noise"] < 0.1 * tau(W) ** 2  # the noise floor is small here, and positive
        assert c["e_sd_ci"][0] < c["e_sd"] < c["e_sd_ci"][1]
    for g in stats["regression"]:
        if g["field"] == "e_var_corrected":
            assert g["b_width"] == pytest.approx(-1.0, abs=0.6)
            assert g["b_head_dim"] == pytest.approx(0.0, abs=0.6)
            assert g["b_width_ci"][0] < g["b_width"] < g["b_width_ci"][1]
    eight = [s for s in stats["same_heads"] if s["heads"] == 8]
    assert {tuple(s["small"]) for s in eight} == {(128, 16)} and {tuple(s["large"]) for s in eight} == {(512, 64)}
    for s in eight:  # tau(512) / tau(128) = 0.5
        assert s["sd_ratio"] == pytest.approx(0.5, abs=0.3)

    for p in stats["population"]:
        assert len(p["seeds"]) >= SEEDS - 1
        t16 = [t for t in p["transfer"] if t["depth"] == 16]
        assert all(t["shift_log2_ci"] is not None and t["pearson"] > 0.5 for t in t16)
        assert len(p["seed_control"]) == 2

    g = stats["gpu_check"]
    assert g["p_value"] < 0.01
    by = {b["label"]: b["mean_residual"] for b in g["by_gpu"]}
    assert 0.006 < by["Tesla P4"] - by["Tesla T4"] < 0.013


def test_scale_takes_missing_runs_from_var(campaign):
    root, _, _ = campaign
    stats, runs = S.analyse("scale", root, n_boot=100, k_noise=100)
    assert len(stats["substituted_from_var"]) == 2 * 5 * 3  # seeds 1-2, 5 LRs, L8 + two L16
    assert all(r["final"] is not None for r in runs)
    kinds = {p["kind"] for p in stats["noise"]["pairs"]}
    assert kinds == {"replicate", "var/scale"}
    assert sum(p["kind"] == "var/scale" for p in stats["noise"]["pairs"]) == 15  # seed 0: L8 + two L16, 5 LRs
    assert {(c["alpha"], c["depth"]) for c in stats["h10"]} == {(0.5, 16), (0.5, 32), (1.0, 16), (1.0, 32)}
    assert all(c["n_seeds"] == 3 and "e_sd_ci" not in c for c in stats["h10"])  # 3 seeds: no bootstrap
    assert stats["regression"] == []
    assert len(stats["population"][0]["seeds"]) == 3


def test_run_writes_json_csv_tables_and_figures(campaign):
    pytest.importorskip("matplotlib")
    root, _, _ = campaign
    for stage in ("var", "scale"):
        S.run(stage, plot=True, latex=True, root=root, n_boot=50, k_noise=50)
        out = root / "results" / "seed_transfer" / stage
        assert json.loads((out / "analysis.json").read_text())["stage"] == stage
        assert (out / "runs_tidy.csv").read_text().count("\n") == len(json.loads(
            (root / "configs" / "seed_transfer" / stage / "manifest.json").read_text())["runs"]) + 1
        for name in ("figS1_{}_landscapes.pdf", "figS2_{}_transfer_error.png", "figS4_{}_noise.pdf",
                     "tab_{}_h10.tex", "tab_{}_noise.tex", "tab_{}_population.tex", "tab_{}_gpu.tex"):
            assert (out / name.format(stage)).exists(), name.format(stage)
    assert (root / "results/seed_transfer/var/figS3_var_h10.pdf").exists()
    assert (root / "results/seed_transfer/var/tab_var_regression.tex").exists()
    assert (root / "results/seed_transfer/scale/figS5_scale_optimum_vs_depth.pdf").exists()
