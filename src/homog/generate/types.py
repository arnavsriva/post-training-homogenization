"""Backend-neutral request/result types and the backend interface."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from homog.generate.entropy import TokenStats


@dataclass(frozen=True)
class GenRequest:
    """k samples for one prompt. Token ids come from the HF tokenizer for every backend."""

    prompt_token_ids: tuple[int, ...]
    n: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    max_tokens: int
    seed: int
    stop: tuple[str, ...]
    stop_token_ids: tuple[int, ...]
    logprobs_topk: int  # 0: no log-probs, so no token stats


@dataclass(frozen=True)
class GenSample:
    text: str  # decoded output, cut before the first stop string
    n_tokens: int  # generated token ids, including a final EOS token if one was sampled
    finish_reason: str  # "stop" (EOS or stop string) or "length"
    stop_reason: str | int | None  # the stop string or stop token id, when known
    token_stats: TokenStats | None  # per-position entropy etc.; None if logprobs_topk is 0


class Backend(Protocol):
    name: str

    def generate(self, requests: Sequence[GenRequest]) -> list[list[GenSample]]:
        """One list of `request.n` samples per request, in request order."""
        ...

    def library_versions(self) -> dict[str, str]: ...

    def close(self) -> None: ...
