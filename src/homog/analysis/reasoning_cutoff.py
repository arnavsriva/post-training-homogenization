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

import pandas as pd

from homog.analysis.sensitivity import paired_passk_difference
from homog.analysis.verdict_summary import KEYS, cell_key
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


def lenient_difference(
    verdicts: Iterable[Mapping[str, Any]],
    settings: PassAtKSettings,
    ks: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Per cell and k: pass@k under D-078 (`primary`) and under the lenient sensitivity, and their
    difference with a paired bootstrap CI over prompts."""
    return paired_passk_difference(verdicts, lenient_status, settings, ks, "lenient")
