"""Token-entropy statistics from the model's raw (T = 1) next-token log-probs (D-034, D-038).

vLLM returns only the top-k log-probs per generated position (k = 20 here), not the full
distribution. Per position, with p_i the model's true probabilities of its k most likely tokens:

    M   = sum_{i<=k} p_i                 top-k mass (tail mass = 1 - M)
    q_i = p_i / M                        top-k distribution, renormalized
    H~  = -sum_{i<=k} q_i log q_i        renormalized top-k entropy: the primary statistic

H~ is the entropy of the model's next-token distribution conditioned on the top-k set. The
exact entropy decomposes as

    H = h(M) + M * H~ + (1 - M) * H_tail

with h the binary entropy and H_tail the entropy of the renormalized tail. So H~ -> H as the
tail mass -> 0, and H~ <= log k (2.996 nats for k = 20) however flat the distribution is. H~ is
not a bound on H in general, so we also keep the truncated entropy
H_k = -sum_{i<=k} p_i log p_i = M (H~ - log M), which is a lower bound (H_k <= H), and the tail
mass per token. Backends that see full logits (the CPU path) also store the exact H, which lets
us measure the approximation error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict

METHOD = "topk_renormalized_raw"


@dataclass(frozen=True)
class TokenStats:
    """Per generated position of one sample (float64; stored as float16 in the side .npz)."""

    entropy: np.ndarray  # renormalized top-k entropy H~
    tail_mass: np.ndarray  # 1 - M
    sampled_logprob: np.ndarray  # raw log-prob of the sampled token
    exact_entropy: np.ndarray | None = None  # only when the backend sees full logits

    def __post_init__(self) -> None:
        n = len(self.entropy)
        arrays = [self.tail_mass, self.sampled_logprob]
        if self.exact_entropy is not None:
            arrays.append(self.exact_entropy)
        if any(len(a) != n for a in arrays):
            raise ValueError("token stats arrays must have one entry per generated position")

    @property
    def n_positions(self) -> int:
        return len(self.entropy)

    @property
    def truncated_entropy(self) -> np.ndarray:
        """H_k = M (H~ - log M), a lower bound on the exact entropy."""
        m = 1.0 - self.tail_mass
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(m > 0, m * (self.entropy - np.log(m)), 0.0)


def topk_token_stats(
    topk_logprobs: np.ndarray,
    sampled_logprobs: np.ndarray,
    exact_entropy: np.ndarray | None = None,
) -> TokenStats:
    """Stats from a (positions, k) array of top-k raw log-probs; -inf entries count as absent."""
    lp = np.asarray(topk_logprobs, dtype=np.float64)
    if lp.ndim != 2:
        raise ValueError("topk_logprobs must be a 2-D (positions, k) array")
    p = np.exp(lp)
    mass = p.sum(axis=1)
    if lp.shape[0] and not (mass > 0).all():
        raise ValueError("every position needs at least one finite log-prob")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mass = np.log(mass)
        q = p / mass[:, None]
        terms = np.where(p > 0, q * (lp - log_mass[:, None]), 0.0)
    entropy = np.maximum(-terms.sum(axis=1), 0.0)
    return TokenStats(
        entropy=entropy,
        tail_mass=np.clip(1.0 - mass, 0.0, 1.0),
        sampled_logprob=np.asarray(sampled_logprobs, dtype=np.float64),
        exact_entropy=None if exact_entropy is None else np.asarray(exact_entropy, np.float64),
    )


class EntropySummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str  # METHOD: renormalized top-k entropy of the raw (T = 1) distribution
    topk: int
    n_positions: int
    threshold: float  # nats
    mean: float | None  # of H~
    median: float | None
    p90: float | None
    max: float | None
    share_above_threshold: float | None  # fraction of positions with H~ > threshold
    tail_mass_mean: float | None
    tail_mass_max: float | None
    truncated_mean: float | None  # mean of H_k, a lower bound on the exact entropy
    exact_mean: float | None  # only when the backend sees full logits
    sampled_logprob_sum: float | None  # raw log-likelihood of the sampled tokens


def summarize(stats: TokenStats, topk: int, threshold: float) -> EntropySummary:
    """Per-sample summary over the generated positions."""
    n = stats.n_positions
    if n == 0:
        return EntropySummary(
            method=METHOD,
            topk=topk,
            n_positions=0,
            threshold=threshold,
            mean=None,
            median=None,
            p90=None,
            max=None,
            share_above_threshold=None,
            tail_mass_mean=None,
            tail_mass_max=None,
            truncated_mean=None,
            exact_mean=None,
            sampled_logprob_sum=0.0,
        )
    h = stats.entropy
    return EntropySummary(
        method=METHOD,
        topk=topk,
        n_positions=n,
        threshold=threshold,
        mean=float(h.mean()),
        median=float(np.median(h)),
        p90=float(np.percentile(h, 90)),
        max=float(h.max()),
        share_above_threshold=float((h > threshold).mean()),
        tail_mass_mean=float(stats.tail_mass.mean()),
        tail_mass_max=float(stats.tail_mass.max()),
        truncated_mean=float(stats.truncated_entropy.mean()),
        exact_mean=None if stats.exact_entropy is None else float(stats.exact_entropy.mean()),
        sampled_logprob_sum=float(stats.sampled_logprob.sum()),
    )
