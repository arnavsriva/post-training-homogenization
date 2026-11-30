"""Per-sample token-entropy summaries from the model's raw (T = 1) next-token log-probs.

vLLM returns only the top-k log-probs per position (k <= 20 by default), so the primary
statistic is the top-k truncated entropy  H_k = -sum_{i<=k} p_i log p_i  over the *true*
probabilities of the k most likely tokens. H_k is a lower bound on the exact entropy; the
missing probability mass is reported as `tail_mass_mean` (Q-003, D-034). Backends that see
full logits (the CPU path) also report the exact entropy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict


class EntropySummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str  # "topk_raw": top-k truncated entropy of the raw distribution
    topk: int
    n_positions: int
    mean: float | None
    median: float | None
    p90: float | None
    max: float | None
    tail_mass_mean: float | None
    exact_mean: float | None  # only when the backend sees full logits
    sampled_logprob_sum: float | None  # raw log-likelihood of the sampled tokens


def topk_entropy(logprobs: Sequence[float]) -> tuple[float, float]:
    """(truncated entropy, missing mass) for the top-k log-probs at one position."""
    probs = [math.exp(lp) for lp in logprobs]
    h = -sum(p * lp for p, lp in zip(probs, logprobs, strict=True) if p > 0.0)
    return h, max(0.0, 1.0 - sum(probs))


def summarize(
    topk_logprobs: Sequence[Sequence[float]],
    topk: int,
    sampled_logprobs: Sequence[float] | None = None,
    exact_entropies: Sequence[float] | None = None,
) -> EntropySummary:
    """Summary over the generated positions of one sample."""
    stats = [topk_entropy(lps[:topk]) for lps in topk_logprobs]
    n = len(stats)
    if sampled_logprobs is not None and len(sampled_logprobs) != n:
        raise ValueError("sampled_logprobs must have one entry per position")
    if exact_entropies is not None and len(exact_entropies) != n:
        raise ValueError("exact_entropies must have one entry per position")
    if n == 0:
        return EntropySummary(
            method="topk_raw",
            topk=topk,
            n_positions=0,
            mean=None,
            median=None,
            p90=None,
            max=None,
            tail_mass_mean=None,
            exact_mean=None,
            sampled_logprob_sum=0.0 if sampled_logprobs is not None else None,
        )
    h = np.array([s[0] for s in stats], dtype=np.float64)
    tail = np.array([s[1] for s in stats], dtype=np.float64)
    return EntropySummary(
        method="topk_raw",
        topk=topk,
        n_positions=n,
        mean=float(h.mean()),
        median=float(np.median(h)),
        p90=float(np.percentile(h, 90)),
        max=float(h.max()),
        tail_mass_mean=float(tail.mean()),
        exact_mean=float(np.mean(exact_entropies)) if exact_entropies is not None else None,
        sampled_logprob_sum=float(sum(sampled_logprobs)) if sampled_logprobs is not None else None,
    )
