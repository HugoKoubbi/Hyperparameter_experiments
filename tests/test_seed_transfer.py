"""cluster/seed_transfer.py: the Stage A / pilot design (protocol tests 2, 3, 8 and 10 for the existing code)."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from depthlab.config import config_hash, from_dict, validate
from depthlab.data import TokenStream
from depthlab.parameterization import scaling_for
from depthlab.train import build

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("seed_transfer", ROOT / "cluster" / "seed_transfer.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Write configs and manifests under tmp_path instead of the repository."""
    monkeypatch.setattr(st, "ROOT", tmp_path)
    monkeypatch.setattr(st, "paths", lambda s: (tmp_path / "configs" / s, Path("runs/seed_transfer") / s,
                                                 tmp_path / "results" / s))
    return tmp_path


def _cfg(raw):
    cfg = from_dict(copy.deepcopy(raw))
    validate(cfg)
    return cfg


def test_stage_a_design_is_the_protocol_grid():
    runs = st.design("stage_a", st.DEFAULT_TOKENS, 2e-3, 8)
    assert len(runs) == 8 * 5 * (2 * 3 + 1)  # seeds x LRs x (L=4,16 per alpha + shared L0)
    cfgs = [_cfg(r["raw"]) for r in runs]
    assert {c.param.preset for c in cfgs} == {"alpha_family"}
    assert {c.model.depth for c in cfgs} == {4, 8, 16}
    assert {c.data.data_seed for c in cfgs} == {0}
    assert {c.train.seed for c in cfgs} == set(range(8))
    assert {round(r["lr"] / 2e-3, 6) for r in runs} == set(st.LR_MULTS)
    assert all(c.train.train_tokens % c.global_batch_tokens == 0 for c in cfgs)
    assert len({config_hash(c) for c in cfgs}) == len(runs)  # test 10: unique hashes
    assert len({r["name"] for r in runs}) == len(runs)
    for r, c in zip(runs, cfgs):
        assert (len(r["alphas"]) == 3) == (c.model.depth == st.L0)
        assert c.param.alpha == r["alphas"][0]


def test_shared_reference_runs_are_alpha_independent():
    """At L0 the three alpha rules give the same model and optimizer, so one run serves all three."""
    tokens = st.whole_step_tokens(st.DEFAULT_TOKENS)
    scalings = [scaling_for(_cfg(st.make_config("t", "x", a, st.L0, 0, 1e-3, tokens))) for a in st.ALPHAS]
    for s in scalings[1:]:
        assert (s.residual_multiplier, s.rules) == (scalings[0].residual_multiplier, scalings[0].rules)
    # and away from L0 they differ, as the transfer test needs
    deep = [scaling_for(_cfg(st.make_config("t", "x", a, 16, 0, 1e-3, tokens))) for a in st.ALPHAS]
    assert len({s.residual_multiplier for s in deep}) == 3
    assert deep[0].residual_multiplier == pytest.approx(2**-0.5)
    assert deep[0].rules["hidden_matrix"].lr_mult == pytest.approx(2**-0.5)
    assert deep[2].rules["hidden_matrix"].lr_mult == pytest.approx(1.0)


def _small(raw, manifest="", **model):
    raw = copy.deepcopy(raw)
    raw["model"].update(vocab_size=257, context_length=32, d_model=64, head_dim=16, ffn_dim=128, **model)
    raw["data"].update(manifest=manifest, microbatch_sequences=2, accumulation_steps=1, val_sequences=4,
                       probe_sequences=2, probe_length=32)
    raw["train"].update(train_tokens=64 * 4, device="cpu")
    raw["optim"]["warmup_tokens"] = 64
    raw["logging"]["wandb"] = False
    return _cfg(raw)


def test_init_is_bitwise_reproducible_per_seed_and_differs_across_seeds():  # tests 2 and 3
    tokens = st.whole_step_tokens(st.DEFAULT_TOKENS)
    a = build(_small(st.make_config("t", "x", 0.5, 4, 3, 1e-3, tokens)), "cpu")[0].state_dict()
    b = build(_small(st.make_config("t", "x", 0.5, 4, 3, 1e-3, tokens)), "cpu")[0].state_dict()
    c = build(_small(st.make_config("t", "x", 0.5, 4, 4, 1e-3, tokens)), "cpu")[0].state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["blocks.0.attn.w_qkv"], c["blocks.0.attn.w_qkv"])


def test_paired_runs_see_the_same_batches(tiny_manifest):  # test 8
    tokens = st.whole_step_tokens(st.DEFAULT_TOKENS)
    cfgs = [_small(st.make_config("t", "x", a, d, s, lr, tokens), tiny_manifest)
            for a, d, s, lr in ((0.5, 4, 0, 1e-3), (1.0, 16, 5, 4e-3))]
    streams = [TokenStream(c.data.manifest, c.model.context_length, c.data.data_seed) for c in cfgs]
    for cursor in (0, 2, 40):
        xa, ya = streams[0].batch(cursor, 2)
        xb, yb = streams[1].batch(cursor, 2)
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_write_is_idempotent_and_refuses_a_changed_design(sandbox):
    runs = st.design("pilot", st.DEFAULT_TOKENS, None, 1)
    manifest = st.write("pilot", runs, {"tokens": 1})
    assert len(manifest["runs"]) == len(st.PILOT_LRS)
    assert len({e["run_dir"] for e in manifest["runs"]}) == len(st.PILOT_LRS)
    lines = (sandbox / "configs" / "pilot" / "runs.tsv").read_text().splitlines()
    assert [l.split("\t")[1] for l in lines] == [e["run_dir"] for e in manifest["runs"]]
    for e in manifest["runs"]:
        assert config_hash(_cfg(json.loads((sandbox / e["config"]).read_text()))) == e["config_hash"]
    assert st.write("pilot", runs, {"tokens": 1}) == manifest  # same design: no-op
    with pytest.raises(SystemExit, match="different design"):
        st.write("pilot", st.design("pilot", st.DEFAULT_TOKENS // 2, None, 1), {"tokens": 1})
    st.write("stage_a", st.design("stage_a", st.DEFAULT_TOKENS, 2e-3, 1), {})
    with pytest.raises(SystemExit, match="different design"):  # another centre: other file names
        st.write("stage_a", st.design("stage_a", st.DEFAULT_TOKENS, 1e-3, 1), {})


def test_stage_a_needs_a_center_lr():
    with pytest.raises(SystemExit, match="center-lr"):
        st.design("stage_a", st.DEFAULT_TOKENS, None, 8)


# ------------------------------------------------------------------ deep family, Monte-Carlo statistics, init MC

import math

import numpy as np

from depthlab import init_mc as imc
from depthlab.mc import loglog_slope, mean_ci, paired_difference


def test_deep_family_design():
    runs = st.design("deep", st.DEFAULT_TOKENS, 1e-3)
    assert len(runs) == 8 * (1 + 2 * 3)  # seeds x (shared L0 + 2 alphas x L = 16, 32, 64)
    cfgs = [_cfg(r["raw"]) for r in runs]
    assert {(c.model.width, c.model.head_dim, c.model.n_heads) for c in cfgs} == {(512, 32, 16)}
    assert {c.global_batch_tokens for c in cfgs} == {32768}  # same batch as the base family
    assert {c.model.depth for c in cfgs} == {8, 16, 32, 64}
    assert {c.param.alpha for c in cfgs if c.model.depth != st.L0} == {0.5, 1.0}
    assert {c.optim.lr for c in cfgs} == {1e-3}
    assert len({config_hash(c) for c in cfgs}) == len(runs)
    st.check_shared_reference("deep")


def test_existing_pilot_configs_are_unchanged():
    """Adding the deep family must not change a pilot that may already be submitted."""
    for r in st.design("pilot", st.DEFAULT_TOKENS, None):
        path = ROOT / "configs" / "seed_transfer" / "pilot" / f"{r['name']}.json"
        if path.exists():
            assert path.read_text() == json.dumps(r["raw"], indent=2) + "\n"


def test_mean_ci_and_paired_difference():
    c = mean_ci([1.0, 2.0, 3.0, math.inf, None])
    assert (c["n"], c["n_nonfinite"], c["mean"], c["sd"]) == (3, 1, 2.0, 1.0)
    assert c["hi"] - c["mean"] == pytest.approx(4.303 / math.sqrt(3))
    d = paired_difference({0: 5.0, 1: 7.0, 2: 1.0}, {1: 6.0, 2: 0.5, 3: 9.0})
    assert (d["n"], d["mean"]) == (2, 0.75)


@pytest.mark.parametrize("p", [-0.5, 0.0, 0.25])
def test_loglog_slope_recovers_a_known_exponent(p):
    rng = np.random.default_rng(1)
    z = rng.standard_normal(400)  # the same seeds at every depth: paired
    samples = {L: {s: L**p * z[s] for s in range(400)} for L in (8, 16, 32, 64)}
    fit = loglog_slope(samples, stat="sd", n_boot=300)
    assert fit["paired"] and fit["slope"] == pytest.approx(p, abs=1e-9)  # exact: sd scales exactly
    noisy = {L: {s: L**p * rng.standard_normal() for s in range(400)} for L in (8, 16, 32, 64)}
    fit = loglog_slope(noisy, stat="sd", n_boot=300)
    assert fit["lo"] < p < fit["hi"] and fit["hi"] - fit["lo"] < 0.2


def test_seed_mc_counts_shared_runs_for_every_alpha_and_divergence_as_inf():
    rows = [{"lr_mult": 1.0, "alphas": "0.5/1", "depth": 8, "init_seed": s, "final_val_loss": 3.0 + 0.1 * s}
            for s in range(3)]
    rows += [{"lr_mult": 1.0, "alphas": f"{a:g}", "depth": 16, "init_seed": s, "final_val_loss": 2.9 + 0.1 * s}
             for a in (0.5, 1.0) for s in range(3)]
    rows[-1]["final_val_loss"] = math.inf
    mc = st.seed_mc(rows, [0.5, 1.0])
    cells = {(c["alpha"], c["depth"]): c for c in mc["cells"]}
    assert cells[(0.5, 8)]["n"] == cells[(1.0, 8)]["n"] == 3
    assert cells[(1.0, 16)]["n_nonfinite"] == 1 and cells[(0.5, 16)]["n_nonfinite"] == 0
    diffs = {d["alpha"]: d for d in mc["differences"]}
    assert diffs[0.5]["mean"] == pytest.approx(0.1) and diffs[1.0]["n"] == 2


def _tiny_raw(alpha):
    raw = st.make_config("t", "x", alpha, 8, 0, 1e-3, st.whole_step_tokens(st.DEFAULT_TOKENS))
    raw["model"].update(vocab_size=257, context_length=32, d_model=64, head_dim=16, ffn_dim=128)
    raw["data"]["probe_length"] = 32
    return raw


def test_init_mc_draws_the_training_initialization_and_swaps_alpha_exactly(tiny_manifest):
    raw = _tiny_raw(0.5)
    raw["data"]["manifest"] = tiny_manifest
    cfg, model = imc.draw(raw, 16, 3)
    trained = build(cfg, "cpu")[0].state_dict()
    assert all(torch.equal(model.state_dict()[k], trained[k]) for k in trained)

    from depthlab.data import fixed_windows
    x, y, _ = fixed_windows(tiny_manifest, "val", 2, 32)
    swapped = {r["alpha"]: r for r in imc.sample(raw, [16], [0.5, 1.0], [3], x, y)}
    direct = imc.sample(_tiny_raw(1.0), [16], [1.0], [3], x, y)[0]  # drawn with alpha = 1 from the start
    assert swapped[1.0] == direct
    assert swapped[0.5]["branch_multiplier"] == pytest.approx(2**-0.5)


def test_init_mc_increment_scales_like_l_to_the_half_minus_alpha(tiny_manifest):
    from depthlab.data import fixed_windows
    x, y, _ = fixed_windows(tiny_manifest, "val", 2, 32)
    rows = imc.sample(_tiny_raw(0.5), [8, 64], [0.5, 1.0], range(12), x, y)
    summ = imc.summarise(rows)
    exps = {(e["alpha"], e["observable"]): e for e in summ["exponents"]}
    # 0.5 - alpha: 0 and -0.5; loose bounds (width 64, 12 seeds, two depths)
    assert abs(exps[(0.5, "inc_1")]["slope"]) < 0.15
    assert -0.65 < exps[(1.0, "inc_1")]["slope"] < -0.35
    assert "Exponents" in imc.format_summary(summ)


# ------------------------------------------------------------------ width x head_dim stages (H1 at scale, H10)


def test_shape_stages_design():
    pilot = st.design("width_pilot", st.DEFAULT_TOKENS, None)
    assert len(pilot) == 3 * len(st.PILOT_LRS)
    var = st.design("var", st.DEFAULT_TOKENS, {128: 4e-3, 256: 4e-3, 512: 3e-3})
    per_seed = 5 * 2 * 3 * (1 + 2 * 1)  # mults x head_dims x widths x (shared L0 + 2 alphas at L = 16)
    replicates = 4 * 2 * 3 * (1 + 2 * 1)
    assert len(var) == 8 * per_seed + replicates
    assert sum(r["replicate"] for r in var) == replicates
    cfgs = [_cfg(r["raw"]) for r in var]
    assert len({config_hash(c) for c in cfgs}) == len(var) == len({r["name"] for r in var})
    for r, c in zip(var, cfgs):
        assert c.global_batch_tokens == 32768 and 64 % c.data.microbatch_sequences == 0
        assert st.memory_gb(c.model.width, c.model.head_dim, c.model.depth, c.data.microbatch_sequences) <= st.MEMORY_BUDGET_GB
        assert c.model.ffn_dim == 11 * c.model.width // 4 and c.model.head_dim == r["head_dim"]
        assert c.optim.lr == pytest.approx({128: 4e-3, 256: 4e-3, 512: 3e-3}[c.model.width] * r["lr_mult"])
    scale = st.design("scale", st.DEFAULT_TOKENS, 4e-3)
    assert {(_cfg(r["raw"]).model.width, _cfg(r["raw"]).model.depth) for r in scale} == {(512, 8), (512, 16), (512, 32)}
    assert {round(r["lr_mult"], 3) for r in scale} == {0.707, 1.0, 1.414, 2.0, 2.828}
    # the full factorial is still reachable: 7-point grid via --mults (tested through design_shapes)
    full = dict(st.STAGES["var"], head_dims=(16, 32, 64), mults=st.GRID7)
    assert len(st.design_shapes("var", full, st.whole_step_tokens(st.DEFAULT_TOKENS), {128: 4e-3, 256: 4e-3, 512: 4e-3},
                                1, None)) == 7 * 3 * 3 * 3 + 3 * 3 * 3  # one seed: 189 runs + 27 replicates (seed 0, x1)


def test_replicates_differ_only_in_their_name():
    var = {r["name"]: r for r in st.design("var", st.DEFAULT_TOKENS, 4e-3)}
    reps = [r for r in var.values() if r["replicate"]]
    assert reps
    for r in reps:
        a, b = copy.deepcopy(r["raw"]), copy.deepcopy(var[r["name"][:-3]]["raw"])
        assert a["logging"]["name"] != b["logging"]["name"]
        a["logging"]["name"] = b["logging"]["name"] = None
        assert a == b


def test_parse_centers_and_microbatch_rule():
    assert st.parse_centers("4e-3", (128, 512)) == {128: 4e-3, 512: 4e-3}
    assert st.parse_centers("128:4e-3,512:2e-3", (128, 512)) == {128: 4e-3, 512: 2e-3}
    with pytest.raises(SystemExit, match="no value"):
        st.parse_centers("128:4e-3", (128, 512))
    assert st.microbatch_for(256, 64, 16) == 32  # Stage A's shape keeps Stage A's microbatch
    assert st.microbatch_for(1024, 64, 16) < st.microbatch_for(512, 64, 16) <= st.microbatch_for(512, 64, 8)


def test_weights_do_not_depend_on_head_dim_at_fixed_width():
    """What makes head_dim comparisons paired, in the init Monte-Carlo and in training."""
    tokens = st.whole_step_tokens(st.DEFAULT_TOKENS)
    nets = []
    for hd in (16, 32):
        raw = st.make_config("t", "x", 0.5, 8, 0, 1e-3, tokens, "base", 128, hd)
        nets.append(imc.draw(raw, 8, 5)[1].state_dict())
    assert all(torch.equal(nets[0][k], nets[1][k]) for k in nets[0])


def test_init_mc_grid_tables(tiny_manifest):
    from depthlab.data import fixed_windows
    x, y, _ = fixed_windows(tiny_manifest, "val", 2, 32)
    summaries = {}
    for hd in (16, 32):
        raw = _tiny_raw(0.5)
        raw["model"]["head_dim"] = hd
        summaries[f"W64_h{hd}"] = imc.summarise(imc.sample(raw, [8, 16], [0.5, 1.0], range(4), x, y))
    text = imc.format_grid(summaries)
    assert "| 64 | 16 | 4 |" in text and "| 64 | 32 | 2 |" in text and "Depth exponent" in text
