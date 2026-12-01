"""pass@k: the unbiased estimator of Chen et al. (2021) with a bootstrap over prompts (D-044).

For a prompt with n samples of which c pass, pass@k = 1 - C(n-c, k) / C(n, k), computed in the
numerically stable product form of Chen et al.'s reference code. A model's pass@k is the mean
over prompts; its confidence interval is the percentile bootstrap that resamples prompts with
replacement (samples within a prompt are not resampled: the estimator already averages over
them).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def pass_at_k_matrix(ns: Sequence[int], cs: Sequence[int], ks: Sequence[int]) -> np.ndarray:
    """Per-prompt pass@k, shape (prompts, len(ks))."""
    if len(ns) != len(cs):
        raise ValueError("one n and one c per prompt")
    return np.array([[pass_at_k(n, c, k) for k in ks] for n, c in zip(ns, cs, strict=True)])


@dataclass(frozen=True)
class PassAtK:
    k: int
    estimate: float
    ci_low: float
    ci_high: float
    n_prompts: int


def bootstrap_pass_at_k(
    ns: Sequence[int],
    cs: Sequence[int],
    ks: Sequence[int],
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 0,
    chunk: int = 1000,
) -> list[PassAtK]:
    """Mean pass@k over prompts for each k, with a percentile bootstrap CI over prompts."""
    per_prompt = pass_at_k_matrix(ns, cs, ks)
    n_prompts = per_prompt.shape[0]
    if n_prompts == 0:
        raise ValueError("no prompts")
    rng = np.random.default_rng(seed)
    uniform = np.full(n_prompts, 1.0 / n_prompts)
    means = []
    for start in range(0, n_bootstrap, chunk):
        size = min(chunk, n_bootstrap - start)
        weights = rng.multinomial(n_prompts, uniform, size=size)  # resampled prompt counts
        means.append(weights @ per_prompt / n_prompts)
    boot = np.concatenate(means)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(boot, [alpha, 1.0 - alpha], axis=0)
    estimate = per_prompt.mean(axis=0)
    return [
        PassAtK(int(k), float(e), float(lo), float(hi), n_prompts)
        for k, e, lo, hi in zip(ks, estimate, low, high, strict=True)
    ]
