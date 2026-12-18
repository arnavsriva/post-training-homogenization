"""Text and code embedders, and the on-disk embedding cache (D-047).

`HFEmbedder` loads a pinned Hub revision in float32 (never quantized or half precision: the
vectors feed thresholds) and returns L2-normalized rows:
  - pooling "cls": the first token's last hidden state (GTE-ModernBERT's model card);
  - pooling "unixcoder_mean": UniXcoder's encoder-only input `<s> <encoder-only> </s> code </s>`
    and the mean of the last hidden states over all its tokens (Microsoft's reference class,
    CodeBERT/UniXcoder/unixcoder.py).
Texts longer than `max_length` tokens are cut; `n_truncated` counts them.

`EmbeddingCache` stores vectors under `<output_root>/embeddings/<embedder key>/`, one `.npz`
per generation shard and view, keyed by the sha256 of each text. A lookup embeds only texts
it does not hold and rewrites the file atomically, so the cache survives killed sessions and
is shared by every later metric setting (a new clustering threshold re-clusters cached
vectors) and by the annotation scorer.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from homog.generate.config import EMBEDDINGS_DIR
from homog.generate.shards import write_bytes_atomic
from homog.metrics.config import EmbedderSpec


class Embedder(Protocol):
    @property
    def key(self) -> str: ...

    def fingerprint(self) -> dict[str, Any]: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _batches(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Indices grouped longest first so that a batch's padded size stays within max_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    for i in order:
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= max_tokens:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


class HFEmbedder:
    def __init__(self, spec: EmbedderSpec, device: str = "cpu") -> None:
        self.spec = spec
        self.device = device
        self.n_truncated = 0
        self._model: Any = None
        self._tokenizer: Any = None

    @property
    def key(self) -> str:
        return self.spec.key

    def fingerprint(self) -> dict[str, Any]:
        return {
            "repo_id": self.spec.repo_id,
            "revision": self.spec.revision,
            "pooling": self.spec.pooling,
            "max_length": self.spec.max_length,
            "dtype": "float32",
        }

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        rev = self.spec.revision
        self._tokenizer = AutoTokenizer.from_pretrained(self.spec.repo_id, revision=rev)
        model = AutoModel.from_pretrained(self.spec.repo_id, revision=rev, dtype=torch.float32)
        self._model = model.to(self.device).eval()

    def _ids(self, text: str) -> list[int]:
        tok = self._tokenizer
        if self.spec.pooling == "unixcoder_mean":
            tokens = tok.tokenize(text)
            if len(tokens) > self.spec.max_length - 4:
                self.n_truncated += 1
                tokens = tokens[: self.spec.max_length - 4]
            tokens = [tok.cls_token, "<encoder-only>", tok.sep_token, *tokens, tok.sep_token]
            return list(tok.convert_tokens_to_ids(tokens))
        ids = tok(text, truncation=False)["input_ids"]
        if len(ids) > self.spec.max_length:
            self.n_truncated += 1
            ids = [*ids[: self.spec.max_length - 1], ids[-1]]  # keep the closing [SEP]
        return list(ids)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self._load()
        import torch

        ids = [self._ids(t) for t in texts]
        pad = self._tokenizer.pad_token_id
        out: list[np.ndarray | None] = [None] * len(texts)
        for batch in _batches([len(i) for i in ids], self.spec.max_batch_tokens):
            width = max(len(ids[i]) for i in batch)
            input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, i in enumerate(batch):
                input_ids[row, : len(ids[i])] = torch.tensor(ids[i])
                mask[row, : len(ids[i])] = 1
            input_ids, mask = input_ids.to(self.device), mask.to(self.device)
            with torch.inference_mode():
                hidden = self._model(input_ids=input_ids, attention_mask=mask).last_hidden_state
                if self.spec.pooling == "cls":
                    pooled = hidden[:, 0]
                else:
                    m = mask.unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * m).sum(1) / m.sum(1)
                pooled = torch.nn.functional.normalize(pooled.float(), dim=1)
            for row, i in enumerate(batch):
                out[i] = pooled[row].cpu().numpy()
        return np.stack([v for v in out if v is not None]).astype(np.float32)


class EmbeddingCache:
    """Content-addressed vectors of one embedder, in one file per (cache path, view)."""

    def __init__(self, root: Path, embedder: Embedder) -> None:
        self.dir = root / EMBEDDINGS_DIR / embedder.key
        self.embedder = embedder
        self.n_computed = 0
        self.n_reused = 0

    def path(self, rel: Path, name: str) -> Path:
        return self.dir / rel / f"{name}.npz"

    def _read(self, path: Path) -> dict[str, np.ndarray]:
        if not path.exists():
            return {}
        with np.load(path) as z:
            return dict(zip(z["hashes"].tolist(), z["vectors"], strict=True))

    def get(self, rel: Path, name: str, texts: Sequence[str]) -> np.ndarray:
        """Vectors of `texts` in order; computes and stores the missing ones."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        path = self.path(rel, name)
        stored = self._read(path)
        hashes = [text_hash(t) for t in texts]
        missing = list(dict.fromkeys(h for h in hashes if h not in stored))
        if missing:
            first = {h: t for h, t in zip(hashes, texts, strict=True)}
            vectors = self.embedder.embed([first[h] for h in missing])
            stored.update(zip(missing, vectors, strict=True))
            keys = sorted(stored)
            buf = io.BytesIO()
            np.savez(buf, hashes=np.array(keys), vectors=np.stack([stored[k] for k in keys]))
            write_bytes_atomic(path, buf.getvalue())
        self.n_computed += len(missing)
        self.n_reused += len(set(hashes)) - len(missing)
        return np.stack([stored[h] for h in hashes]).astype(np.float32)
