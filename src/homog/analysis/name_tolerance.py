"""D-080's name-tolerant sensitivity (the author's Q-017 decision): samples graded as a missing
entry point because the model renamed the function ("differ_at_one_bit_pos" for
"differ_At_One_Bit_Pos") are graded again with the name restored, in
verdicts/<run>_name_tolerant/ (homog.verify.stage.name_tolerant_unit). The primary grade keeps
EvalPlus' exact names; this is reported once.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

from homog.analysis.sensitivity import paired_passk_difference
from homog.analysis.verdict_summary import KEYS, cell_key
from homog.verify.config import PassAtKSettings

Key = tuple[str, str, str, str, str, int]  # cell, prompt id, sample


def _key(v: Mapping[str, Any]) -> Key:
    return (*cell_key(v), v["prompt_id"], v["sample_idx"])


def tolerant_status(
    tolerant: Iterable[Mapping[str, Any]],
) -> Callable[[Mapping[str, Any]], str]:
    """A sample's status under the sensitivity: its regraded status if it was regraded."""
    by_key = {_key(t): t["status"] for t in tolerant}
    return lambda v: by_key.get(_key(v), v["status"])


def tolerant_counts(
    verdicts: Iterable[Mapping[str, Any]], tolerant: Iterable[Mapping[str, Any]]
) -> pd.DataFrame:
    """Per cell: samples, those graded as a missing entry point, those with a renamed function,
    and how many of those pass once renamed."""
    rows: dict[tuple[str, ...], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for v in verdicts:
        c = rows[cell_key(v)]
        c["samples"] += 1
        c["missing_entry_point"] += v["outcome"] == "missing_entry_point" or (
            v["outcome"] == "truncated_no_answer"
            and (v.get("error") or "").startswith("missing_entry_point")
        )
    for t in tolerant:
        c = rows[cell_key(t)]
        c["renamed"] += 1
        c["renamed_pass"] += t["status"] == "pass"
    cols = ["samples", "missing_entry_point", "renamed", "renamed_pass"]
    table = [
        {**dict(zip(KEYS, k, strict=True)), **{c: v.get(c, 0) for c in cols}}
        for k, v in sorted(rows.items())
    ]
    out = pd.DataFrame(table, columns=[*KEYS, *cols])
    out["renamed_share"] = out["renamed"] / out["samples"].where(out["samples"] > 0)
    return out


def tolerant_difference(
    verdicts: Sequence[Mapping[str, Any]],
    tolerant: Sequence[Mapping[str, Any]],
    settings: PassAtKSettings,
    ks: Sequence[int] | None = None,
) -> pd.DataFrame:
    """pass@k with exact names (primary) and name-tolerant, with the paired difference."""
    return paired_passk_difference(
        verdicts, tolerant_status(tolerant), settings, ks, "name_tolerant"
    )
