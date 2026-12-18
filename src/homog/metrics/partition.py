"""NoveltyBench v1.0 equivalence classifier and partition of one prompt's samples (D-048).

The classifier, its input and its threshold follow `classifier_score` and
`equivalence_check_classifier` in src/partition.py of github.com/novelty-bench/novelty-bench
(commit 64a23be6b18e):
  - tokenizer of microsoft/deberta-v3-large, model
    yimingzhang/deberta-v3-large-generation-similarity;
  - input `[CLS] a[:128 tokens] [SEP] b[:128 tokens] [SEP]`, token types 0 up to the first
    [SEP] and 1 after it;
  - score = softmax(logits)[1]; two responses are equivalent if they are identical strings or
    the score exceeds 0.102;
  - a response joins the class of the first class head (first member) it is equivalent to,
    scored as (head, response).
Their code scores one pair at a time; we pad pairs into batches with an attention mask, which
changes nothing but floating-point rounding. Float32 on any device.

NoveltyBench's current default (v1.1) partitions with a paid API judge instead; its numbers are
not comparable with v1.0's (their README), and we do not send samples to external services.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from homog.metrics.config import PartitionSpec
from homog.metrics.diversity import greedy_partition


class PairScorer(Protocol):
    threshold: float

    def fingerprint(self) -> dict[str, Any]: ...

    def scores(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


class NoveltyBenchClassifier:
    def __init__(self, spec: PartitionSpec, device: str = "cpu") -> None:
        self.spec = spec
        self.threshold = spec.threshold
        self.device = device
        self.n_scored = 0
        self._model: Any = None
        self._tokenizer: Any = None

    def fingerprint(self) -> dict[str, Any]:
        s = self.spec
        return {
            "method": "noveltybench-v1.0-classifier",
            "repo_id": s.repo_id,
            "revision": s.revision,
            "tokenizer": f"{s.tokenizer_repo_id}@{s.tokenizer_revision}",
            "max_length": s.max_length,
            "threshold": s.threshold,
            "dtype": "float32",
        }

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        s = self.spec
        self._tokenizer = AutoTokenizer.from_pretrained(
            s.tokenizer_repo_id, revision=s.tokenizer_revision
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            s.repo_id, revision=s.revision, dtype=torch.float32
        )
        self._model = model.to(self.device).eval()

    def _encode(self, a: str, b: str) -> tuple[list[int], list[int]]:
        tok = self._tokenizer
        ids = [tok.cls_token_id]
        for s in (a, b):
            ids.extend(
                tok.encode(s, truncation=True, max_length=self.spec.max_length,
                           add_special_tokens=False)
            )  # fmt: skip
            ids.append(tok.sep_token_id)
        first = ids.index(tok.sep_token_id) + 1
        return ids, [0] * first + [1] * (len(ids) - first)

    def scores(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        self._load()
        import torch

        out: list[float] = []
        pad = self._tokenizer.pad_token_id
        for start in range(0, len(pairs), self.spec.batch_size):
            enc = [self._encode(a, b) for a, b in pairs[start : start + self.spec.batch_size]]
            width = max(len(ids) for ids, _ in enc)
            ids = torch.full((len(enc), width), pad, dtype=torch.long)
            types = torch.zeros((len(enc), width), dtype=torch.long)
            mask = torch.zeros((len(enc), width), dtype=torch.long)
            for row, (i, t) in enumerate(enc):
                ids[row, : len(i)] = torch.tensor(i)
                types[row, : len(t)] = torch.tensor(t)
                mask[row, : len(i)] = 1
            with torch.inference_mode():
                logits = self._model(
                    input_ids=ids.to(self.device),
                    token_type_ids=types.to(self.device),
                    attention_mask=mask.to(self.device),
                ).logits
            out.extend(logits.float().softmax(-1)[:, 1].cpu().tolist())
        self.n_scored += len(pairs)
        return out


def partition_responses(responses: Sequence[str], scorer: PairScorer) -> list[int]:
    """NoveltyBench v1.0's partition of one prompt's responses, in the given order."""

    def matches(i: int, heads: list[int]) -> list[bool]:
        verdict: dict[int, bool] = {h: True for h in heads if responses[h] == responses[i]}
        rest = [h for h in heads if h not in verdict]
        scores = scorer.scores([(responses[h], responses[i]) for h in rest])
        verdict.update({h: s > scorer.threshold for h, s in zip(rest, scores, strict=True)})
        return [verdict[h] for h in heads]

    return greedy_partition(len(responses), matches)
