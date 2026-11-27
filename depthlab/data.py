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


GPT2_EOS = "<|endoftext|>"


def gpt2_truncated_tokenizer(gpt2_dir: Path, out_dir: Path, vocab_size: int):
    """GPT-2's byte-level BPE cut to its first vocab_size - 257 merges, plus <|endoftext|> as the last id.

    GPT-2 ids are the 256 byte symbols, then one id per merge in rank order (id 256 + r for merge r), then
    <|endoftext|> (50256). Keeping the first N merges gives a complete BPE tokenizer: every text still encodes (down to
    bytes), nothing maps to an unknown token, ids are 0 .. vocab_size - 1, and they coincide with GPT-2's ids except
    <|endoftext|>. Keeping the most frequent ids instead would not: a dropped id's merge is still applied.
    """
    try:
        from tokenizers import Tokenizer
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("the GPT-2 tokenizer requires the 'tokenizers' package") from exc

    vocab_path, merges_path = Path(gpt2_dir) / "vocab.json", Path(gpt2_dir) / "merges.txt"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    lines = merges_path.read_text(encoding="utf-8").splitlines()
    merges = [tuple(line.split()) for line in lines if line and not line.startswith("#version")]
    n_merges = vocab_size - 257
    if not 0 <= n_merges <= len(merges):
        raise ValueError(f"vocab_size must be in [257, {len(merges) + 257}]")
    if any(vocab.get("".join(m)) != 256 + r for r, m in enumerate(merges)):
        raise ValueError(f"{vocab_path}: ids are not 256 bytes + merges in rank order (not GPT-2's files?)")
    by_id = {i: tok for tok, i in vocab.items()}
    kept = {by_id[i]: i for i in range(256 + n_merges)}
    tokenizer = Tokenizer(BPE(vocab=kept, merges=merges[:n_merges]))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)  # GPT-2's regex split
    tokenizer.decoder = ByteLevelDecoder()
    tokenizer.add_special_tokens([GPT2_EOS])
    eos_id = tokenizer.token_to_id(GPT2_EOS)
    if eos_id != vocab_size - 1 or tokenizer.get_vocab_size() != vocab_size:
        raise ValueError(f"truncated tokenizer has {tokenizer.get_vocab_size()} ids and EOS {eos_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_dir / "tokenizer.json"))
    return tokenizer, {
        "type": "gpt2_truncated",
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "special_tokens": {GPT2_EOS: eos_id},
        "merges_kept": n_merges,
        "source": {"vocab.json": _sha256(vocab_path), "merges.txt": _sha256(merges_path)},
        "file": "tokenizer.json",
        "sha256": _sha256(out_dir / "tokenizer.json"),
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
    gpt2_dir: Path | None = None,
) -> dict:
    """Split `source`, train or select a tokenizer, and write immutable token shards.

    The corpus is streamed: memory use does not grow with its size. `bpe_train_docs` limits
    the BPE tokenizer training to the first N training documents (default: all of them).
    """
    if val_every < 1:
        raise ValueError("val_every must be positive")
    if tokenizer not in ("bytes", "bpe", "gpt2"):
        raise ValueError("tokenizer must be 'bytes', 'bpe' or 'gpt2'")
    if tokenizer == "gpt2" and gpt2_dir is None:
        raise ValueError("the gpt2 tokenizer needs gpt2_dir (GPT-2's vocab.json and merges.txt)")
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
    elif tokenizer == "gpt2":
        encoder, tokenizer_info = gpt2_truncated_tokenizer(gpt2_dir, out_dir, vocab_size)
        eos = tokenizer_info["eos_id"]
        dtype = np.uint16 if vocab_size <= 1 << 16 else np.uint32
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
        "dtype": np.dtype(dtype).name,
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
        if os.environ.get("DEPTHLAB_DATA_IN_RAM") == "1":
            # One sequential read instead of a random 1 KB read per window: on Lustre (Jean-Zay $SCRATCH) the random
            # reads cost 0.2-0.6 s per batch, more than the step itself. Same tokens, same batches.
            self.tokens = np.fromfile(self.tokens.filename, dtype=self.tokens.dtype)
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
