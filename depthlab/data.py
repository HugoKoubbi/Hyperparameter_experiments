"""Data preparation (immutable token shards + manifest) and a replayable training stream.

The default tokenizer is raw UTF-8 bytes plus one EOS id (vocab 257). An optional
Byte-Pair Encoding tokenizer can be trained on the training documents; its tokenizer.json
and vocabulary metadata are stored beside the immutable shards.

Packing policy: documents are concatenated in document-ID order, each followed by EOS;
fixed windows may cross document boundaries and attention is not masked at EOS.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

MANIFEST_SCHEMA = 1
DOC_SEPARATOR = "<|endoftext|>"
BYTE_TOKENIZER = {"type": "bytes+eos", "vocab_size": 257, "eos_id": 256, "special_tokens": {"<eos>": 256}}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _documents(source: Path, max_docs: int | None):
    """Yield stripped, non-empty documents one at a time (the corpus is never held in memory)."""
    yielded = 0
    buffer = ""
    with open(source, encoding="utf-8") as f:
        while max_docs is None or yielded < max_docs:
            chunk = f.read(1 << 24)
            buffer += chunk
            parts = buffer.split(DOC_SEPARATOR)
            buffer = parts.pop() if chunk else ""
            if not chunk:
                parts.append(buffer)
            for part in parts:
                doc = part.strip()
                if doc:
                    yield doc
                    yielded += 1
                    if max_docs is not None and yielded >= max_docs:
                        return
            if not chunk:
                return


def _bpe_tokenizer(docs, out_dir: Path, vocab_size: int, min_frequency: int):
    try:
        from tokenizers import Tokenizer
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.trainers import BpeTrainer
    except ImportError as exc:
        raise RuntimeError("BPE preparation requires the 'tokenizers' package") from exc

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<eos>", "<unk>"],
    )
    tokenizer.train_from_iterator(docs, trainer=trainer)
    tokenizer.save(str(out_dir / "tokenizer.json"))
    eos_id = tokenizer.token_to_id("<eos>")
    unk_id = tokenizer.token_to_id("<unk>")
    if eos_id is None or unk_id is None:
        raise ValueError("BPE tokenizer did not contain its required special tokens")
    return tokenizer, {
        "type": "bpe",
        "vocab_size": tokenizer.get_vocab_size(),
        "eos_id": eos_id,
        "unk_id": unk_id,
        "special_tokens": {"<eos>": eos_id, "<unk>": unk_id},
        "file": "tokenizer.json",
        "sha256": _sha256(out_dir / "tokenizer.json"),
        "requested_vocab_size": vocab_size,
        "min_frequency": min_frequency,
    }


def prepare(
    source: Path,
    out_dir: Path,
    val_every: int,
    max_docs: int | None = None,
    tokenizer: str = "bytes",
    vocab_size: int = 8192,
    min_frequency: int = 2,
    bpe_train_docs: int | None = None,
) -> dict:
    """Split `source`, train or select a tokenizer, and write immutable token shards.

    The corpus is streamed: memory use does not grow with its size. `bpe_train_docs` limits
    the BPE tokenizer training to the first N training documents (default: all of them).
    """
    if val_every < 1:
        raise ValueError("val_every must be positive")
    if tokenizer not in ("bytes", "bpe"):
        raise ValueError("tokenizer must be 'bytes' or 'bpe'")
    if tokenizer == "bpe" and (vocab_size < 4 or min_frequency < 1):
        raise ValueError("BPE vocab_size must be at least 4 and min_frequency must be positive")
    if bpe_train_docs is not None and bpe_train_docs < 1:
        raise ValueError("bpe_train_docs must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)

    def train_docs():
        trained = 0
        for doc_id, doc in enumerate(_documents(source, max_docs)):
            if doc_id % val_every != 0:
                yield doc
                trained += 1
                if bpe_train_docs is not None and trained >= bpe_train_docs:
                    return

    if tokenizer == "bpe":
        first = next(iter(train_docs()), None)
        if first is None:
            raise ValueError("BPE training needs at least one training document; lower val_every")
        encoder, tokenizer_info = _bpe_tokenizer(train_docs(), out_dir, vocab_size, min_frequency)
        if bpe_train_docs is not None:
            tokenizer_info["bpe_train_docs"] = bpe_train_docs
        eos = tokenizer_info["eos_id"]
        dtype = np.uint32
    else:
        encoder, tokenizer_info, eos = None, BYTE_TOKENIZER, BYTE_TOKENIZER["eos_id"]
        dtype = np.uint16

    paths = {name: out_dir / f"{name}.bin" for name in ("train", "val")}
    tmps = {name: path.with_name(f".{path.name}.tmp-{os.getpid()}") for name, path in paths.items()}
    files = {name: open(tmp, "wb") for name, tmp in tmps.items()}
    counts = {"train": {"documents": 0, "tokens": 0}, "val": {"documents": 0, "tokens": 0}}

    def emit(doc_ids, token_lists):
        for doc_id, tokens in zip(doc_ids, token_lists):
            name = "val" if doc_id % val_every == 0 else "train"
            array = np.append(np.asarray(tokens, dtype=dtype), dtype(eos))
            files[name].write(array.tobytes())
            counts[name]["documents"] += 1
            counts[name]["tokens"] += int(array.size)

    try:
        batch_ids, batch_docs = [], []
        for doc_id, doc in enumerate(_documents(source, max_docs)):
            batch_ids.append(doc_id)
            batch_docs.append(doc)
            if len(batch_docs) == 2048:
                emit(batch_ids, _encode(batch_docs, encoder))
                batch_ids, batch_docs = [], []
        if batch_docs:
            emit(batch_ids, _encode(batch_docs, encoder))
        for f in files.values():
            f.flush()
            os.fsync(f.fileno())
    finally:
        for f in files.values():
            f.close()
    for name in paths:
        os.replace(tmps[name], paths[name])

    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "source": {"path": str(source.resolve()), "sha256": _sha256(source), "bytes": source.stat().st_size},
        "selection": {"separator": DOC_SEPARATOR, "strip": True, "drop_empty": True, "max_docs": max_docs},
        "split_rule": f"doc_id % {val_every} == 0 -> val, else train (doc_id = index after selection)",
        "tokenizer": tokenizer_info,
        "packing": "concatenate docs in doc_id order, EOS after each; windows may cross documents; no EOS attention mask",
        "dtype": "uint32" if tokenizer == "bpe" else "uint16",
        "splits": {},
    }
    for name, path in paths.items():
        manifest["splits"][name] = {
            "file": path.name,
            "documents": counts[name]["documents"],
            "tokens": counts[name]["tokens"],
            "sha256": _sha256(path),
        }
    _write_atomic(out_dir / "manifest.json", json.dumps(manifest, indent=2).encode())
    return manifest


def _encode(docs: list[str], encoder) -> list:
    if encoder is None:
        return [np.frombuffer(doc.encode("utf-8"), dtype=np.uint8) for doc in docs]
    return [e.ids for e in encoder.encode_batch(docs)]


def load_manifest(path: str | Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _open_split(manifest_path: str | Path, split: str) -> np.memmap:
    manifest, _ = load_manifest(manifest_path)
    info = manifest["splits"][split]
    return np.memmap(Path(manifest_path).parent / info["file"], dtype=np.dtype(manifest["dtype"]), mode="r")


@dataclass
class StreamState:
    cursor: int = 0  # global index of the next unconsumed training window


class TokenStream:
    """Window k covers tokens [k*T, k*T + T + 1). Pass p visits windows in a permutation
    seeded by (data_seed, p). A batch is a pure function of (data_seed, cursor)."""

    def __init__(self, manifest_path: str | Path, context_length: int, data_seed: int):
        self.tokens = _open_split(manifest_path, "train")
        self.T = context_length
        self.data_seed = data_seed
        self.n_windows = (len(self.tokens) - 1) // context_length
        if self.n_windows < 1:
            raise ValueError("training split is shorter than one window")
        self._perm_pass, self._perm = -1, None

    def _window_index(self, global_index: int) -> tuple[int, int]:
        p, offset = divmod(global_index, self.n_windows)
        if p != self._perm_pass:
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.data_seed, p])))
            self._perm_pass, self._perm = p, rng.permutation(self.n_windows)
        return p, int(self._perm[offset])

    def window_ids(self, cursor: int, count: int) -> list[tuple[int, int]]:
        return [self._window_index(cursor + i) for i in range(count)]

    def batch(self, cursor: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self.tokens[w * self.T : w * self.T + self.T + 1] for _, w in self.window_ids(cursor, count)]
        block = torch.from_numpy(np.stack(rows).astype(np.int64))
        return block[:, :-1], block[:, 1:]

    def passes_completed(self, cursor: int) -> int:
        return cursor // self.n_windows


def fixed_windows(manifest_path: str | Path, split: str, count: int, length: int) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """The first `count` non-overlapping windows of a split: a fixed, RNG-free evaluation set."""
    tokens = _open_split(manifest_path, split)
    available = (len(tokens) - 1) // length
    if available < count:
        raise ValueError(f"{split} split has {available} windows of length {length}, need {count}")
    block = torch.from_numpy(np.stack([tokens[i * length : i * length + length + 1] for i in range(count)]).astype(np.int64))
    return block[:, :-1], block[:, 1:], list(range(count))
