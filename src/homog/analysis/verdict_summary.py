"""Verdict counts and pass@k per model x format x task x decoder (D-043 to D-045)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from homog.analysis.run_summary import load_records
from homog.metrics.passk import bootstrap_pass_at_k
from homog.verify.config import PassAtKSettings
from homog.verify.records import Outcome

OUTCOMES: tuple[str, ...] = Outcome.__args__  # type: ignore[attr-defined]
STATUSES = ("pass", "fail", "extraction_failed")
# What each fail or extraction failure was ("pass" is already a status).
DETAIL_OUTCOMES = tuple(o for o in OUTCOMES if o != "pass")
KEYS = ["model", "format", "task", "decoder"]


def load_verdicts(verdict_run_dir: Path) -> list[dict[str, Any]]:
    """Verdicts of every shard the unit manifests list as complete."""
    return load_records(verdict_run_dir)


def cell_key(v: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        f"{v['model_id']}@{v['revision'][:12]}",
        v["prompt_format"],
        f"{v['task']}-{v['split']}",
        v["decoding"],
    )


def verdict_counts(verdicts: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Per cell: the truncation rate (D-045), then samples per status (pass, fail,
    extraction_failed) and per detailed outcome, base few-shot samples cut at a stop sequence
    when graded, and prompts whose reference solution failed on the verifying machine.

    Truncation is a property of the sample, reported beside the verdicts: a truncated sample
    is a pass, a test failure, or `truncated_no_answer`, never an extraction failure."""
    rows = [
        {
            **dict(zip(KEYS, cell_key(v), strict=True)),
            "status": v["status"],
            "outcome": v["outcome"],
            "truncated": v["truncated"],
            "stop_cut": v["stop_cut"] is not None,
            "bad_reference": v["reference_ok"] is False,
            "prompt_id": v["prompt_id"],
        }
        for v in verdicts
    ]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    out = df.groupby(KEYS).agg(
        samples=("outcome", "size"),
        prompts=("prompt_id", "nunique"),
        truncation_rate=("truncated", "mean"),
        truncated=("truncated", "sum"),
        stop_cut=("stop_cut", "sum"),
    )
    statuses = df.groupby([*KEYS, "status"]).size().unstack("status", fill_value=0)
    out = out.join(statuses.reindex(columns=list(STATUSES), fill_value=0))
    outcomes = df.groupby([*KEYS, "outcome"]).size().unstack("outcome", fill_value=0)
    out = out.join(outcomes.reindex(columns=list(DETAIL_OUTCOMES), fill_value=0))
    bad = df[df["bad_reference"]].groupby(KEYS)["prompt_id"].nunique()
    out["bad_reference_prompts"] = bad.reindex(out.index, fill_value=0)
    return out.reset_index()


def compact(counts: pd.DataFrame) -> pd.DataFrame:
    """For printing: short model names, and outcome columns that are zero everywhere dropped."""
    out = counts.copy()
    out["model"] = out["model"].str.split("/").str[-1]
    out["truncation_rate"] = out["truncation_rate"].round(3)
    optional = (*DETAIL_OUTCOMES, "stop_cut", "bad_reference_prompts")
    return out.drop(columns=[c for c in optional if not out[c].any()])


def passk_table(
    verdicts: Iterable[Mapping[str, Any]],
    settings: PassAtKSettings,
    ks: Iterable[int] | None = None,
) -> pd.DataFrame:
    """pass@k with bootstrap CIs per unit. Every sample counts, truncated ones included
    (D-045), so each prompt of a cell must have the same n. Prompts whose reference solution
    failed on the verifying machine are left out."""
    per_prompt: dict[tuple[str, ...], dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )
    for v in verdicts:
        if v["reference_ok"] is False:
            continue
        counts = per_prompt[cell_key(v)][v["prompt_id"]]
        counts[0] += 1
        counts[1] += v["status"] == "pass"
    rows = []
    for key, prompts in sorted(per_prompt.items()):
        ns = [n for n, _ in prompts.values()]
        cs = [c for _, c in prompts.values()]
        if len(set(ns)) != 1:
            raise ValueError(f"{key}: samples per prompt differ ({sorted(set(ns))}); n is fixed")
        max_k = min(settings.max_k, ns[0])
        wanted = [k for k in (ks or range(1, max_k + 1)) if k <= max_k]
        for r in bootstrap_pass_at_k(
            ns, cs, wanted, settings.n_bootstrap, settings.confidence, settings.seed
        ):
            rows.append(
                {
                    **dict(zip(KEYS, key, strict=True)),
                    "k": r.k,
                    "pass_at_k": r.estimate,
                    "ci_low": r.ci_low,
                    "ci_high": r.ci_high,
                    "prompts": r.n_prompts,
                }
            )
    return pd.DataFrame(rows)
