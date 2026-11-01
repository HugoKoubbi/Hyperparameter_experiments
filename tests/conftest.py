import random

import pytest

from depthlab.config import from_dict, validate
from depthlab.data import DOC_SEPARATOR, prepare


@pytest.fixture(scope="session")
def tiny_manifest(tmp_path_factory):
    rng = random.Random(0)
    words = ["the", "cat", "sat", "on", "a", "mat", "and", "dog", "ran", "to", "big", "red", "ball", "home"]
    docs = [" ".join(rng.choice(words) for _ in range(rng.randint(20, 80))) + "." for _ in range(400)]
    root = tmp_path_factory.mktemp("data")
    source = root / "corpus.txt"
    source.write_text(f"\n{DOC_SEPARATOR}\n".join(docs))
    prepare(source, root / "shards", val_every=10)
    return str(root / "shards" / "manifest.json")


def make_cfg(manifest: str = "", **sections):
    """Tiny config whose multipliers are all non-trivial (m_w = 2, m_L = 2)."""
    raw = {
        "model": {"vocab_size": 257, "context_length": 32, "width": 64, "depth": 2, "head_dim": 16, "ffn_dim": 128},
        "param": {"preset": "completep", "base_width": 32, "base_depth": 1},
        "optim": {"lr": 3e-3, "warmup_tokens": 256},
        "data": {"manifest": manifest, "microbatch_sequences": 4, "accumulation_steps": 1, "val_sequences": 8,
                 "probe_sequences": 4, "probe_length": 32},
        "train": {"train_tokens": 10 * 4 * 32, "log_interval_steps": 1, "eval_interval_steps": 3,
                  "checkpoint_interval_steps": 4},
    }
    for section, values in sections.items():
        raw[section].update(values)
    cfg = from_dict(raw)
    validate(cfg)
    return cfg


@pytest.fixture
def tiny_cfg(tiny_manifest):
    return make_cfg(tiny_manifest)


@pytest.fixture(scope="session")
def tiny_bpe_manifest(tmp_path_factory):
    root = tmp_path_factory.mktemp("bpe_data")
    source = root / "corpus.txt"
    docs = ["the cat sat on the mat", "the cat ran home", "the dog sat at home", "the dog ran"]
    source.write_text(f"\n{DOC_SEPARATOR}\n".join(docs))
    prepare(source, root / "shards", val_every=4, tokenizer="bpe", vocab_size=32, min_frequency=1)
    return root / "shards" / "manifest.json"
