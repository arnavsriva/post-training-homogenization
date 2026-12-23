"""pass@k under a grading sensitivity, paired with the primary grade (D-078, D-080).

The same prompts and samples are graded two ways; the difference of the two pass@k estimates
gets a percentile bootstrap CI that resamples prompts with replacement, one draw for both.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from homog.analysis.verdict_summary import KEYS, cell_key
from homog.metrics.passk import pass_at_k_matrix
from homog.verify.config import PassAtKSettings


def _bootstrap_mean(
    values: np.ndarray, n_bootstrap: int, confidence: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Percentile bootstrap over rows (prompts) of the column means of `values`."""
    n = values.shape[0]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=n_bootstrap)
    boot = weights @ values / n
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(boot, [alpha, 1.0 - alpha], axis=0)
    return low, high


def paired_passk_difference(
    verdicts: Iterable[Mapping[str, Any]],
    alt_status: Callable[[Mapping[str, Any]], str],
    settings: PassAtKSettings,
    ks: Sequence[int] | None = None,
    name: str = "alternative",
) -> pd.DataFrame:
    """Per cell and k: pass@k as graded (`primary`) and with each sample's status replaced by
    `alt_status(verdict)` (column `name`), and their difference (`name` minus primary) with a
    paired bootstrap CI over prompts. Prompts whose reference solution failed on the verifying
    machine are left out, as in pass@k."""
    per_prompt: dict[tuple[str, ...], dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0, 0])
    )
    for v in verdicts:
        if v["reference_ok"] is False:
            continue
        c = per_prompt[cell_key(v)][v["prompt_id"]]
        c[0] += 1
        c[1] += v["status"] == "pass"
        c[2] += alt_status(v) == "pass"
    rows = []
    for key, prompts in sorted(per_prompt.items()):
        ns = [n for n, _, _ in prompts.values()]
        if len(set(ns)) != 1:
            raise ValueError(f"{key}: samples per prompt differ ({sorted(set(ns))}); n is fixed")
        max_k = min(settings.max_k, ns[0])
        wanted = [k for k in (ks or range(1, max_k + 1)) if k <= max_k]
        strict = pass_at_k_matrix(ns, [c for _, c, _ in prompts.values()], wanted)
        alt = pass_at_k_matrix(ns, [c for _, _, c in prompts.values()], wanted)
        low, high = _bootstrap_mean(
            alt - strict, settings.n_bootstrap, settings.confidence, settings.seed
        )
        for i, k in enumerate(wanted):
            rows.append(
                {
                    **dict(zip(KEYS, key, strict=True)),
                    "k": k,
                    "primary": float(strict[:, i].mean()),
                    name: float(alt[:, i].mean()),
                    "difference": float((alt[:, i] - strict[:, i]).mean()),
                    "diff_ci_low": float(low[i]),
                    "diff_ci_high": float(high[i]),
                    "prompts": len(ns),
                }
            )
    return pd.DataFrame(rows)
