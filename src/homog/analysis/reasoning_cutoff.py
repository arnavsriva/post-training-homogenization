"""D-078's reasoning cutoff: which samples it affects, and pass@k under its lenient sensitivity.

Primary rule: a truncated sample of a reasoning format cut off before its reasoning ended fails
(homog.verify.truncation). Each such verdict also carries `lenient_status`, its grade on the last
complete answer in the cut-off text. `affected_counts` counts the samples per cell; and
`lenient_difference` gives pass@k both ways with a paired bootstrap CI of the difference
(lenient minus primary), the appendix table.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from homog.analysis.verdict_summary import KEYS, cell_key
from homog.metrics.passk import pass_at_k_matrix
from homog.verify.config import PassAtKSettings

FOOTNOTE_SHARE = 0.01  # the author's threshold: under ~1% of samples everywhere -> a footnote


def lenient_status(v: Mapping[str, Any]) -> str:
    """The sample's status under the lenient sensitivity (its own status unless cut off)."""
    return v.get("lenient_status") or v["status"]


def affected_counts(verdicts: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Per cell: samples, truncated, cut off inside the reasoning, of those how many hold a
    complete answer in the reasoning (graded leniently) and how many of those pass; and the
    share of the cell's samples whose grade the rule changes (`changed`: an answer it ignores)."""
    rows: dict[tuple[str, ...], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for v in verdicts:
        c = rows[cell_key(v)]
        c["samples"] += 1
        c["truncated"] += bool(v["truncated"])
        cut = bool(v.get("cut_in_reasoning"))
        c["cut_in_reasoning"] += cut
        answered = cut and v.get("lenient_outcome") not in (None, "truncated_no_answer")
        c["answer_in_reasoning"] += answered
        c["lenient_pass"] += answered and v.get("lenient_status") == "pass"
    out = pd.DataFrame(
        [{**dict(zip(KEYS, k, strict=True)), **c} for k, c in sorted(rows.items())],
        columns=[
            *KEYS,
            "samples",
            "truncated",
            "cut_in_reasoning",
            "answer_in_reasoning",
            "lenient_pass",
        ],
    )
    out["changed_share"] = out["answer_in_reasoning"] / out["samples"]
    out["pass_lost_share"] = out["lenient_pass"] / out["samples"]
    return out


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


def lenient_difference(
    verdicts: Iterable[Mapping[str, Any]],
    settings: PassAtKSettings,
    ks: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Per cell and k: pass@k under D-078 (`primary`) and under the lenient sensitivity, and their
    difference with a paired bootstrap CI over prompts. Prompts whose reference solution failed
    on the verifying machine are left out, as in pass@k."""
    per_prompt: dict[tuple[str, ...], dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0, 0])
    )
    for v in verdicts:
        if v["reference_ok"] is False:
            continue
        c = per_prompt[cell_key(v)][v["prompt_id"]]
        c[0] += 1
        c[1] += v["status"] == "pass"
        c[2] += lenient_status(v) == "pass"
    rows = []
    for key, prompts in sorted(per_prompt.items()):
        ns = [n for n, _, _ in prompts.values()]
        if len(set(ns)) != 1:
            raise ValueError(f"{key}: samples per prompt differ ({sorted(set(ns))}); n is fixed")
        max_k = min(settings.max_k, ns[0])
        wanted = [k for k in (ks or range(1, max_k + 1)) if k <= max_k]
        strict = pass_at_k_matrix(ns, [c for _, c, _ in prompts.values()], wanted)
        lenient = pass_at_k_matrix(ns, [c for _, _, c in prompts.values()], wanted)
        low, high = _bootstrap_mean(
            lenient - strict, settings.n_bootstrap, settings.confidence, settings.seed
        )
        for i, k in enumerate(wanted):
            rows.append(
                {
                    **dict(zip(KEYS, key, strict=True)),
                    "k": k,
                    "primary": float(strict[:, i].mean()),
                    "lenient": float(lenient[:, i].mean()),
                    "difference": float((lenient[:, i] - strict[:, i]).mean()),
                    "diff_ci_low": float(low[i]),
                    "diff_ci_high": float(high[i]),
                    "prompts": len(ns),
                }
            )
    return pd.DataFrame(rows)
