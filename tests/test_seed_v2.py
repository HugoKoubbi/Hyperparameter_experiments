"""Campaign v2: truncated GPT-2 tokenizer and uint16 shards, depth-independent weight decay, final checkpoints
without Adam moments, and the cluster/seed_v2.py design."""

import copy
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from depthlab import checkpoint as ckpt
from depthlab.config import config_hash, from_dict, validate
from depthlab.data import DOC_SEPARATOR, TokenStream, gpt2_truncated_tokenizer, prepare
from depthlab.parameterization import scaling_for
from depthlab.train import train

from conftest import make_cfg

ROOT = Path(__file__).resolve().parents[1]
GPT2 = ROOT / "assets" / "tokenizers" / "gpt2"
sys.path.insert(0, str(ROOT / "cluster"))
import seed_v2  # noqa: E402

TEXT = ("The quick brown fox jumps over the lazy dog. Rare words: antidisestablishmentarianism, "
        "Zyzzyva, été, 日本語, emoji \U0001F600, numbers 3.14159 and 2,718,281.")


@pytest.mark.parametrize("vocab", [257, 1000, 32768, 50257])
def test_gpt2_truncation_is_a_complete_tokenizer(vocab, tmp_path):
    tok, info = gpt2_truncated_tokenizer(GPT2, tmp_path, vocab)
    ids = tok.encode(TEXT).ids
    assert info["vocab_size"] == vocab and info["eos_id"] == vocab - 1
    assert max(ids) < vocab - 1  # ordinary text never produces the EOS id
    assert tok.decode(ids) == TEXT  # nothing is lost: no unknown token
    assert tok.encode("a<|endoftext|>b").ids[1] == vocab - 1


def test_gpt2_truncation_keeps_gpt2_ids_and_is_coarser_when_cut(tmp_path):
    full_tok, _ = gpt2_truncated_tokenizer(GPT2, tmp_path / "full", 50257)
    cut_tok, _ = gpt2_truncated_tokenizer(GPT2, tmp_path / "cut", 1000)
    full_ids, cut_ids = full_tok.encode(TEXT).ids, cut_tok.encode(TEXT).ids
    assert len(cut_ids) > len(full_ids)
    # a token the cut tokenizer can still form has the same id as in GPT-2
    common = set(full_ids) & set(cut_ids)
    assert common and all(i < 1000 for i in common)
    with pytest.raises(ValueError):
        gpt2_truncated_tokenizer(GPT2, tmp_path / "bad", 50258)


def test_gpt2_shards_are_uint16_and_feed_the_stream(tmp_path):
    rng = random.Random(0)
    words = TEXT.split()
    docs = [" ".join(rng.choice(words) for _ in range(rng.randint(30, 60))) for _ in range(60)]
    source = tmp_path / "corpus.txt"
    source.write_text(f"\n{DOC_SEPARATOR}\n".join(docs))
    manifest = prepare(source, tmp_path / "shards", val_every=10, tokenizer="gpt2", vocab_size=32768, gpt2_dir=GPT2)
    assert manifest["dtype"] == "uint16" and manifest["tokenizer"]["type"] == "gpt2_truncated"
    assert manifest["splits"]["val"]["documents"] == 6
    train_ids = np.fromfile(tmp_path / "shards" / "train.bin", dtype=np.uint16)
    assert train_ids.size == manifest["splits"]["train"]["tokens"]
    assert int(train_ids.max()) == 32767  # the EOS after each document
    x, y = TokenStream(tmp_path / "shards" / "manifest.json", 16, 0).batch(0, 2)
    assert x.shape == (2, 16) and torch.equal(x[:, 1:], y[:, :-1])


def test_stream_in_memory_gives_the_same_batches(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    (tmp_path / "train.bin").write_bytes(rng.integers(0, 32768, 5000, dtype=np.uint16).tobytes())
    (tmp_path / "manifest.json").write_text(json.dumps({"dtype": "uint16", "splits": {"train": {"file": "train.bin"}}}))
    mapped = TokenStream(tmp_path / "manifest.json", 32, 3)
    monkeypatch.setenv("DEPTHLAB_DATA_IN_RAM", "1")
    loaded = TokenStream(tmp_path / "manifest.json", 32, 3)
    assert isinstance(mapped.tokens, np.memmap) and not isinstance(loaded.tokens, np.memmap)
    for cursor in (0, 7, 150, 400):  # 400 crosses into the second pass
        for a, b in zip(mapped.batch(cursor, 5), loaded.batch(cursor, 5)):
            assert torch.equal(a, b)


def _hidden(cfg):
    return scaling_for(cfg).rules["hidden_matrix"]


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_independent_depth_decay_keeps_lr_times_decay(alpha):
    def cfg(depth, rule):
        c = make_cfg(model={"depth": depth}, param={"preset": "alpha_family", "alpha": alpha, "base_depth": 2,
                                                     "depth_weight_decay": rule},
                     optim={"weight_decay": 0.1})
        return c
    for depth in (2, 8, 32):
        ind, coup = _hidden(cfg(depth, "independent")), _hidden(cfg(depth, "coupled"))
        assert math.isclose(ind.lr_mult, coup.lr_mult)
        assert math.isclose(ind.lr_mult * ind.weight_decay, _hidden(cfg(2, "independent")).lr_mult
                            * _hidden(cfg(2, "independent")).weight_decay)
        if alpha == 1.0:  # the hidden LR has no depth factor: both rules coincide
            assert math.isclose(ind.weight_decay, coup.weight_decay)
        else:
            m_L = depth / 2
            assert math.isclose(ind.weight_decay, coup.weight_decay * m_L ** (1 - alpha))


def test_old_configs_keep_their_hash():
    """New keys at their implicit values must not change any submitted run's identity."""
    manifest = json.loads((ROOT / "configs/seed_transfer/stage_a/manifest.json").read_text())
    for entry in manifest["runs"][:20]:
        cfg = from_dict(json.loads((ROOT / entry["config"]).read_text()))
        validate(cfg)
        assert config_hash(cfg) == entry["config_hash"], entry["name"]


def test_final_checkpoint_without_adam_state(tiny_manifest, tmp_path):
    cfg = make_cfg(tiny_manifest, train={"final_optimizer_state": False})
    train(copy.deepcopy(cfg), tmp_path / "lean")
    train(make_cfg(tiny_manifest), tmp_path / "full")
    lean = ckpt.load(ckpt.latest_full(tmp_path / "lean"), "full")
    full = ckpt.load(ckpt.latest_full(tmp_path / "full"), "full")
    assert lean["optimizer"]["state"] == {} and lean["optimizer_state_removed"]
    assert full["optimizer"]["state"] and "optimizer_state_removed" not in full
    assert lean["optimizer"]["param_groups"] == full["optimizer"]["param_groups"]
    for k in full["model"]:  # the option changes what is saved, not the training
        assert torch.equal(lean["model"][k], full["model"][k]), k
    with pytest.raises(ValueError, match="Adam state was removed"):
        train(None, tmp_path / "lean", resume=True)
    sessions = [json.loads(l) for l in (tmp_path / "lean" / "metrics.jsonl").read_text().splitlines()]
    assert sessions[0]["event"] == "session" and sessions[0]["device"] == "cpu"


def test_intermediate_checkpoint_keeps_adam_state_and_resumes(tiny_manifest, tmp_path):
    cfg = make_cfg(tiny_manifest, train={"final_optimizer_state": False})
    train(copy.deepcopy(cfg), tmp_path / "a", stop_at_step=4)
    assert ckpt.load(ckpt.latest_full(tmp_path / "a"), "full")["optimizer"]["state"]
    train(None, tmp_path / "a", resume=True)
    train(copy.deepcopy(cfg), tmp_path / "b")
    a, b = (ckpt.load(ckpt.latest_full(tmp_path / r), "full")["model"] for r in ("a", "b"))
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_fp16_needs_cuda():
    with pytest.raises(ValueError, match="only supported on CUDA"):
        make_cfg(train={"precision": "fp16_autocast", "device": "cpu"})


def test_v2_design():
    pilot = seed_v2.design("v2_pilot", ["std", "emb10"], None, 20, "non_embedding", "independent", "bf16_autocast")
    assert len(pilot) == 2 * len(seed_v2.PILOT_LRS)
    assert all(r["alphas"] == [0.5, 1.0] and r["depth"] == 8 for r in pilot)
    raw = pilot[0]["raw"]
    assert raw["model"]["vocab_size"] == 32768 and raw["train"]["compile"] and not raw["train"]["final_optimizer_state"]
    assert raw["train"]["precision"] == "bf16_autocast" and raw["param"]["depth_weight_decay"] == "independent"
    cfg = from_dict(raw)
    steps = cfg.global_batch_tokens
    from depthlab.compute import parameter_counts
    assert cfg.train.train_tokens == int(20 * parameter_counts(cfg)["non_embedding"]) // steps * steps
    assert {r["raw"]["model"]["embedding_multiplier"] for r in pilot} == {1.0, 10.0}

    seeds = seed_v2.design("v2_seeds", ["emb10"], 8e-3, 20, "non_embedding", "independent", "bf16_autocast")
    plain = [r for r in seeds if not r["replicate"]]
    # per seed and LR: depth 8 shared by the alphas, depths 4 and 16 once per alpha
    assert len(plain) == 8 * 7 * (1 + 2 + 2)
    reps = [r for r in seeds if r["replicate"]]
    assert len(reps) == 2 * 5 and all(math.isclose(r["lr_mult"], 1.0) for r in reps)
    tokens = {r["depth"]: r["raw"]["train"]["train_tokens"] for r in plain}
    assert tokens[4] < tokens[8] < tokens[16]
    hashes = {config_hash(from_dict(copy.deepcopy(r["raw"]))) for r in seeds}
    assert len(hashes) == len(seeds)  # replicates differ only by their run name


def test_v2_frozen_embedding_lr_and_tau():
    runs = seed_v2.design("v2_seeds", ["std"], 4e-3, 20, "non_embedding", "independent", "bf16_autocast", seeds=1,
                          embedding_lr=1.6e-2, tau=0.5)
    for r in runs:
        cfg = from_dict(copy.deepcopy(r["raw"]))
        validate(cfg)
        s = scaling_for(cfg)
        emb_lr = cfg.optim.lr * s.rules["embedding"].lr_mult * cfg.optim.module_lr_mults["embedding"]
        assert math.isclose(emb_lr, 1.6e-2)
        hidden = s.rules["hidden_matrix"]
        tau = 1 / (4e-3 * hidden.lr_mult * hidden.weight_decay * cfg.total_steps)
        assert math.isclose(tau, 0.5, rel_tol=1e-9)
    with pytest.raises(SystemExit):
        seed_v2.design("v2_pilot", ["std"], None, 20, "non_embedding", "independent", "bf16_autocast", tau=0.5)


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_relative_depth_decay_follows_the_hidden_lr(alpha):
    """lambda x m_L^(alpha-1): eta/lambda (the equilibrium weight RMS) is depth-free."""
    def hid(depth):
        return _hidden(make_cfg(model={"depth": depth}, param={"preset": "alpha_family", "alpha": alpha,
                                                                 "base_depth": 2, "depth_weight_decay": "relative"},
                                optim={"weight_decay": 0.1}))
    for depth in (2, 8, 32):
        h, h0 = hid(depth), hid(2)
        assert math.isclose(h.lr_mult / h.weight_decay, h0.lr_mult / h0.weight_decay)
        assert math.isclose(h.weight_decay, h0.weight_decay * (depth / 2) ** (alpha - 1))


def test_hp_transfer_design():
    import hp_transfer as hx

    runs = [r for r in hx.design() if r["array"] in ("p4", "p4_deep", "a6000")]
    # P4: 2 shared, 4, 8 (array 62272); P4 deep: 12; A6000: 24, 8 (bridge), 16, 20, 32, 48, 64
    assert len(runs) == len(hx.MULTS) * ((1 + 2 + 2) + 1 * 2 + 7 * 2)
    for r in runs:
        cfg = from_dict(copy.deepcopy(r["raw"]))
        validate(cfg)
        assert cfg.train.train_tokens == hx.TOKENS and cfg.global_batch_tokens == 32768
        assert cfg.param.preset == "complete_d_p" and cfg.param.base_depth == 2
        assert cfg.param.depth_weight_decay == "relative" and cfg.optim.min_lr_ratio == 0.0
        assert cfg.optim.embedding_weight_decay == cfg.optim.readout_weight_decay == 0.1
        assert cfg.model.vocab_size == 32768 and cfg.model.width == 512
        assert (cfg.train.precision, cfg.train.compile) == (("bf16_autocast", True) if r["gpu"] == "a6000"
                                                             else ("fp32", False))
        assert r["depth"] in hx.GPU_CLASSES[r["array"]]["depths"] and r["gpu"] == hx.device(r["array"])
        assert r["name"].startswith(r["gpu"] + "_")
    assert len({r["name"] for r in runs}) == len(runs)
    curves = {(r["gpu"], r["depth"], tuple(r["alphas"])) for r in runs}
    assert all(sum(1 for r in runs if (r["gpu"], r["depth"], tuple(r["alphas"])) == c) == len(hx.MULTS)
               for c in curves)  # every curve has every LR on one GPU type
    assert {r["depth"] for r in runs if r["gpu"] == "p4"} == {2, 4, 8, 12}
    assert {r["depth"] for r in runs if r["gpu"] == "a6000"} == {24, 8, 16, 20, 32, 48, 64}
    assert {r["raw"]["data"]["microbatch_sequences"] for r in runs if r["gpu"] == "a6000" and r["depth"] == 64} == {8}
    a6000 = [r for r in runs if r["array"] == "a6000"]
    assert [r["depth"] for r in a6000[:16]] == [24] * 16 and math.isclose(a6000[0]["lr_mult"], 1.0)  # L24 first
    deep = [r for r in runs if r["array"] == "p4_deep"]
    assert [r["depth"] for r in deep[:16]] == [12] * 16
    assert len(deep) == 16 and {r["raw"]["data"]["microbatch_sequences"] for r in deep} == {4}
    first = [r for r in runs if r["array"] == "p4"][:5]
    assert all(math.isclose(r["lr_mult"], 1.0) for r in first)  # centre LR first


def test_hp_transfer_high_lr():
    import hp_transfer as hx

    runs = hx.design()
    hi = [r for r in runs if r.get("extension") == "hiLR"]
    assert len(hi) == len(hx.HIGH_MULTS) * 10 and {r["array"] for r in hi} == {"p4_hi", "a6000_hi"}
    assert len({r["name"] for r in runs}) == len(runs)
    assert all(r["alphas"] in ([0.5], [0.5, 1.0]) and r["lr_mult"] > max(hx.MULTS) * 1.01 for r in hi)
    ref = {(r["gpu"], r["depth"], tuple(r["alphas"])): r for r in runs
           if r["variant"] == "base" and r["seed"] == 0 and r.get("extension") is None and r["array"] != "a6000"
           or (r["array"] == "a6000" and r["depth"] >= 16)}
    for r in hi:  # identical to the seed-0 curve it extends (GPU type, precision, microbatch), except the LR
        a, b = copy.deepcopy(r["raw"]), copy.deepcopy(ref[(r["gpu"], r["depth"], tuple(r["alphas"]))]["raw"])
        for raw in (a, b):
            raw["optim"]["lr"] = raw["logging"]["name"] = None
        assert a == b
    assert [r["lr_mult"] for r in hi if r["array"] == "a6000_hi"][:6] == [hx.HIGH_MULTS[0]] * 6  # lowest LR first


def test_hp_transfer_low_lr():
    import hp_transfer as hx

    runs = hx.design()
    lo = [r for r in runs if r.get("extension") == "loLR"]
    assert len(lo) == len(hx.LOW_MULTS) * 10 and {r["array"] for r in lo} == {"p4_lo", "a6000_lo"}
    assert len({r["name"] for r in runs}) == len(runs)
    assert all(r["alphas"] in ([1.0], [0.5, 1.0]) and r["lr_mult"] < min(hx.MULTS) * 0.99 for r in lo)
    ref = {(r["gpu"], r["depth"], tuple(r["alphas"])): r for r in runs
           if r["variant"] == "base" and r["seed"] == 0 and r.get("extension") is None
           and (r["array"] != "a6000" or r["depth"] >= 16)}
    for r in lo:
        a, b = copy.deepcopy(r["raw"]), copy.deepcopy(ref[(r["gpu"], r["depth"], tuple(r["alphas"]))]["raw"])
        for raw in (a, b):
            raw["optim"]["lr"] = raw["logging"]["name"] = None
        assert a == b
    assert [round(r["lr_mult"], 3) for r in lo if r["array"] == "a6000_lo"][:6] == [0.25] * 6  # nearest first


def test_hp_transfer_jeanzay_design():
    import hp_transfer as hx

    runs = hx.design(cluster="jeanzay")
    # one GPU type, every depth, both alphas (depth 2 shared), every LR; no bridge, no extensions
    assert len(runs) == len(hx.MULTS) * (1 + 2 * (len(hx.DEPTHS) - 1))
    assert {r["array"] for r in runs} == {"jz"} and {r["gpu"] for r in runs} == {hx.JZ_GPU}
    assert {r["depth"] for r in runs} == set(hx.DEPTHS) and {r["variant"] for r in runs} == {"base"}
    assert len({r["name"] for r in runs}) == len(runs)
    a6000 = {(r["depth"], tuple(r["alphas"]), round(r["lr_mult"], 6)): r for r in hx.design() if r["gpu"] == "a6000"}
    for r in runs:
        cfg = from_dict(copy.deepcopy(r["raw"]))
        validate(cfg)
        assert (cfg.train.precision, cfg.train.compile, cfg.logging.mode) == ("bf16_autocast", True, "offline")
        ref = a6000.get((r["depth"], tuple(r["alphas"]), round(r["lr_mult"], 6)))
        if ref:  # same recipe and summation order as the A6000 curve, only the GPU differs
            a, b = copy.deepcopy(r["raw"]), copy.deepcopy(ref["raw"])
            for raw in (a, b):
                raw["logging"].update(name=None, mode=None)
            assert a == b
    assert math.isclose(runs[0]["lr_mult"], 1.0) and runs[0]["depth"] == max(hx.DEPTHS)  # centre LR, deepest first
    assert hx.primary("jeanzay") == {d: hx.JZ_GPU for d in hx.DEPTHS}
    # the Ceremade design is unaffected by the Jean-Zay table
    assert {r["array"] for r in hx.design()} == set(hx.GPU_CLASSES)


def test_hp_transfer_extensions():
    import hp_transfer as hx

    runs = hx.design()
    ext = [r for r in runs if r["array"] == "p4_ext"]
    assert len(ext) == 50 + 16 + 16  # E1 seeds, E2 independent decay, E3 no decay
    assert len({r["name"] for r in runs}) == len(runs)
    base = {(r["depth"], tuple(r["alphas"]), round(r["lr_mult"], 6)): r for r in runs
            if r["variant"] == "base" and r["seed"] == 0 and r["gpu"] == "p4"}
    for r in ext:
        cfg = from_dict(copy.deepcopy(r["raw"]))
        validate(cfg)
        ref = from_dict(copy.deepcopy(base.get((r["depth"], tuple(r["alphas"]), round(r["lr_mult"], 6)), {}).get("raw")
                                      or hx.make_config("ref", "p4_deep", r["alphas"][0], r["depth"], r["lr"])))
        validate(ref)
        # same arithmetic as the seed-0 curve it is compared with
        assert (cfg.train.precision, cfg.data.microbatch_sequences) == (ref.train.precision, ref.data.microbatch_sequences)
        assert cfg.data.data_seed == 0
        if r["variant"] == "wd0":
            assert cfg.optim.weight_decay == cfg.optim.embedding_weight_decay == cfg.optim.readout_weight_decay == 0.0
        elif r["variant"] == "wdind":
            assert cfg.param.depth_weight_decay == "independent" and r["alphas"] == [0.5]
        else:
            assert r["seed"] in (1, 2) and 0.49 < r["lr_mult"] < 2.01
    assert math.isclose(ext[0]["lr_mult"], 1.0)
