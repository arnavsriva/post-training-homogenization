"""Pilot report: quality, diversity, entropy, throughput and units per checkpoint and task, and
each checkpoint's difference from the baseline (the first model of the experiment) with paired
bootstrap CIs over prompts (D-057).

- pass@1 and pass@16: the unbiased estimator (D-044) over every sample, truncated ones included
  (D-045). Prompts whose reference solution failed on the verifying machine are left out.
- Vendi and strategy counts: from the metric records (D-046 to D-050). Differences are on the
  prompts where the metric is defined in both cells. Strategy counts need >= 2 correct samples,
  so their prompt sets are smaller. "lc" is the length-controlled value (D-051), shown only
  when the fit has enough residual df.
- Token entropy: per sample, the mean over tokens of the renormalized top-20 entropy (D-038,
  biased low). Per prompt, the mean over samples. Per cell, the mean over prompts.
- Throughput: output tokens over generation wall time, per shard (usage.jsonl, D-039).
  Units are Colab compute units: wall time x the GPU's rate in configs/compute.yaml. They
  cover model loads, generation and the logged CPU stages, not setup or idle time, and
  sessions killed mid-model log nothing. So they undercount; Colab's usage page is the
  authority.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from homog.analysis.diversity_summary import estimate
from homog.generate.usage import ComputeRates
from homog.metrics.config import AggregateSettings, MetricsSettings
from homog.metrics.passk import pass_at_k_matrix
from homog.metrics.prompt_metrics import metric_catalog
from homog.verify.truncation import graded_text

PASS_KS = (1, 16)
# per task family: the diversity metrics the pilot reports (strategy = among correct samples)
DIVERSITY_METRICS = {
    "code": ("vendi", "ast_distinct", "cluster_distinct"),
    "math": ("vendi", "cluster_distinct"),
    "open_ended": ("vendi", "distinct_classes"),
}
_SHA = re.compile(r"^[0-9a-f]{40}$")


def model_key(r: Mapping[str, Any]) -> str:
    """The cell key of verdicts, metric records and run summaries: model_id@rev[:12]."""
    return f"{r['model_id']}@{r['revision'][:12]}"


def model_label(r: Mapping[str, Any]) -> str:
    rev = "" if _SHA.match(r["revision"]) else f"@{r['revision']}"
    return f"{r['lineage']}/{r['stage']}{rev}"


def sample_frame(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """One row per generation sample with what the report and the projection need."""
    rows = [
        {
            "model": model_key(r),
            "label": model_label(r),
            "model_id": r["model_id"],
            "revision": r["revision"],
            "resolved_sha": r["resolved_sha"],
            "stage_kind": r["stage_kind"],
            "format": r["prompt_format"],
            "task": r["task"],
            "split": r["split"],
            "decoder": r["decoding"]["name"],
            "prompt_id": r["prompt_id"],
            "n_tokens": r["n_tokens"],
            "n_input_tokens": r["n_input_tokens"],
            "max_tokens": r["decoding"]["max_tokens"],
            "hit_cap": r["finish_reason"] == "length",
            "truncated": graded_text(r).truncated,
            "entropy": (r.get("entropy") or {}).get("mean"),
            "shard": r.get("_shard"),
            "shard_wall_s": r["timing"]["shard_wall_s"],
            "shard_output_tokens": r["timing"]["shard_output_tokens"],
        }
        for r in records
    ]
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Boot:
    mean: np.ndarray  # (cells,)
    lo: np.ndarray
    hi: np.ndarray
    draws: np.ndarray  # (n_bootstrap, cells)


def bootstrap_means(panel: np.ndarray, settings: AggregateSettings) -> Boot:
    """Means over prompts (rows) per cell (column) with a percentile bootstrap over prompts;
    one draw of prompts serves every cell, so differences between columns stay paired."""
    panel = np.asarray(panel, dtype=float)
    if panel.ndim == 1:
        panel = panel[:, None]
    p = panel.shape[0]
    if p == 0:
        nan = np.full(panel.shape[1], np.nan)
        return Boot(nan, nan, nan, np.empty((0, panel.shape[1])))
    rng = np.random.default_rng(settings.seed)
    draws = []
    for start in range(0, settings.n_bootstrap, 1000):
        size = min(1000, settings.n_bootstrap - start)
        w = rng.multinomial(p, np.full(p, 1.0 / p), size=size)
        draws.append(w @ panel / p)
    d = np.concatenate(draws)
    alpha = (1.0 - settings.confidence) / 2.0
    lo, hi = np.quantile(d, [alpha, 1.0 - alpha], axis=0)
    return Boot(panel.mean(axis=0), lo, hi, d)


def diff_ci(draws: np.ndarray, j: int, settings: AggregateSettings) -> tuple[float, float]:
    """CI of column j minus column 0 from paired draws."""
    alpha = (1.0 - settings.confidence) / 2.0
    d = draws[:, j] - draws[:, 0]
    lo, hi = np.quantile(d, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def per_prompt_passk(verdicts: Iterable[Mapping[str, Any]]) -> dict[tuple, dict[str, np.ndarray]]:
    """(model, format, task, decoder) -> prompt_id -> pass@k for PASS_KS."""
    counts: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for v in verdicts:
        if v.get("reference_ok") is False:
            continue
        key = (model_key(v), v["prompt_format"], v["task"], v["decoding"])
        c = counts[key][v["prompt_id"]]
        c[0] += 1
        c[1] += v["status"] == "pass"
    out = {}
    for key, prompts in counts.items():
        ids = sorted(prompts)
        ns = [prompts[i][0] for i in ids]
        ks = [k for k in PASS_KS if k <= min(ns)]
        m = pass_at_k_matrix(ns, [prompts[i][1] for i in ids], ks)
        out[key] = {pid: dict(zip(ks, row, strict=True)) for pid, row in zip(ids, m, strict=True)}
    return out


def per_prompt_metrics(records: Iterable[Mapping[str, Any]]) -> dict[tuple, dict[str, Mapping]]:
    out: dict[tuple, dict[str, Mapping]] = defaultdict(dict)
    for r in records:
        out[(model_key(r), r["prompt_format"], r["task"], r["decoding"])][r["prompt_id"]] = r
    return out


def _fmt(v: float, lo: float | None = None, hi: float | None = None, digits: int = 3) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    s = f"{v:.{digits}f}"
    if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
        s += f" [{lo:.{digits}f}, {hi:.{digits}f}]"
    return s


@dataclass
class Comparison:
    """One metric of one task: each cell's value, and each cell minus the baseline."""

    task: str
    metric: str
    labels: list[str]
    prompts: int
    values: list[str]
    diffs: list[tuple[float, float, float]]  # (diff, lo, hi) per non-baseline cell


def compare(
    task: str,
    metric: str,
    labels: Sequence[str],
    panel: np.ndarray,
    settings: AggregateSettings,
    length: np.ndarray | None = None,
    controlled: bool = False,
) -> Comparison:
    """Paired comparison on a balanced (prompts x cells) panel; cell 0 is the baseline.

    With `controlled`, the D-051 length-controlled estimator on `length` gives the values
    and differences.
    """
    p = panel.shape[0]
    if p == 0:
        return Comparison(task, metric, list(labels), 0, ["n/a"] * len(labels), [])
    if controlled:
        assert length is not None
        est = estimate(panel, length, settings)
        if est.adjusted_draws is None:
            values = ["n/a (too few prompts)"] * len(labels)
            nan3 = (np.nan, np.nan, np.nan)
            return Comparison(task, metric, list(labels), p, values, [nan3] * (len(labels) - 1))
        mean, draws = est.adjusted, est.adjusted_draws
        lo, hi = est.adjusted_ci
    else:
        b = bootstrap_means(panel, settings)
        mean, lo, hi, draws = b.mean, b.lo, b.hi, b.draws
    values = [_fmt(mean[j], lo[j], hi[j]) for j in range(len(labels))]
    diffs = [
        (float(mean[j] - mean[0]), *diff_ci(draws, j, settings)) for j in range(1, len(labels))
    ]
    return Comparison(task, metric, list(labels), p, values, diffs)


def comparisons(
    samples: pd.DataFrame,
    verdicts: Sequence[Mapping[str, Any]],
    metric_records: Sequence[Mapping[str, Any]],
    order: Sequence[str],
    domains: Mapping[str, str],
    settings: MetricsSettings,
    decoder: str,
) -> list[Comparison]:
    """Every task x metric for the cells of `order` (model keys; order[0] is the baseline), in
    their native format."""
    agg = settings.aggregate
    catalog = metric_catalog(settings)
    fmt = {m: samples.loc[samples.model == m, "format"].iloc[0] for m in order}
    labels = [samples.loc[samples.model == m, "label"].iloc[0] for m in order]
    passk = per_prompt_passk(verdicts)
    mrecs = per_prompt_metrics(metric_records)
    out: list[Comparison] = []
    for task in sorted(samples.task.unique(), key=lambda t: (domains.get(t, ""), t)):
        cells = [(m, fmt[m], task, decoder) for m in order]
        if domains.get(task) in ("code", "math") and all(c in passk for c in cells):
            for k in PASS_KS:
                common = sorted(set.intersection(*(set(passk[c]) for c in cells)))
                common = [p for p in common if all(k in passk[c][p] for c in cells)]
                panel = np.array([[passk[c][p][k] for c in cells] for p in common])
                panel = panel.reshape(len(common), len(cells))
                out.append(compare(task, f"pass@{k}", labels, panel, agg))
        for name in DIVERSITY_METRICS.get(domains.get(task, ""), ()):
            if not all(c in mrecs for c in cells):
                continue
            cov = catalog[name].covariate if name in catalog else None
            common = sorted(
                p
                for p in set.intersection(*(set(mrecs[c]) for c in cells))
                if all(
                    mrecs[c][p]["metrics"].get(name) is not None
                    and (cov is None or (mrecs[c][p].get(cov) or 0) > 0)
                    for c in cells
                )
            )
            panel = np.array([[mrecs[c][p]["metrics"][name] for c in cells] for p in common])
            panel = panel.reshape(len(common), len(cells))
            out.append(compare(task, name, labels, panel, agg))
            if cov is not None and common and len(cells) > 1:  # one cell: lc = raw
                length = np.array([[mrecs[c][p][cov] for c in cells] for p in common])
                out.append(compare(task, f"{name} (lc)", labels, panel, agg, length, True))
        ent = samples[(samples.task == task) & (samples.decoder == decoder)].dropna(
            subset=["entropy"]
        )
        by = ent.groupby(["model", "prompt_id"]).entropy.mean().unstack(0)
        if all(m in by.columns for m in order):
            by = by[list(order)].dropna()
            out.append(compare(task, "token entropy", labels, by.to_numpy(), agg))
    return out


def units_for(rows: Iterable[Mapping[str, Any]], rates: ComputeRates | None) -> float | None:
    """Sum of est_units; a row without one is priced from its GPU (None on a CPU runtime)."""
    total, priced = 0.0, False
    for r in rows:
        u = r.get("est_units")
        if u is None and rates is not None:
            rate = rates.units_per_hour(r.get("gpu_name"))
            u = None if rate is None else r["wall_s"] / 3600.0 * rate
        if u is not None:
            total += u
            priced = True
    return total if priced else None


def cell_table(
    samples: pd.DataFrame, usage: Sequence[Mapping[str, Any]], run: str, rates: ComputeRates | None
) -> pd.DataFrame:
    """Per model x format x task x decoder: lengths, truncation, entropy, throughput, units."""
    shard_events = [u for u in usage if u.get("event") == "shard" and u.get("run") == run]
    rows = []
    keys = ["label", "model", "model_id", "resolved_sha", "format", "task", "split", "decoder"]
    for key, g in samples.groupby(keys, sort=False):
        label, _, model_id, sha, fmt, task, split, dec = key
        shards = g.drop_duplicates("shard")
        ev = [
            u
            for u in shard_events
            if (u.get("model_id"), u.get("resolved_sha"), u.get("prompt_format"), u.get("task"),
                u.get("split"), u.get("decoder")) == (model_id, sha, fmt, task, split, dec)
        ]  # fmt: skip
        wall = shards.shard_wall_s.sum()
        rows.append(
            {
                "model": label,
                "format": fmt,
                "task": task,
                "decoder": dec,
                "prompts": g.prompt_id.nunique(),
                "samples": len(g),
                "mean_tokens": g.n_tokens.mean(),
                "hit_cap": g.hit_cap.mean(),
                "tokens_per_s": shards.shard_output_tokens.sum() / wall if wall > 0 else np.nan,
                "gen_hours": wall / 3600.0,
                "gpu": ", ".join(sorted({str(u.get("gpu_name")) for u in ev})) or "?",
                "units": units_for(ev, rates),
            }
        )
    return pd.DataFrame(rows)


def stage_costs(
    usage: Sequence[Mapping[str, Any]], run: str, rates: ComputeRates | None
) -> pd.DataFrame:
    """Per event kind of this run: wall hours and units (model = loads + generation)."""
    rows = []
    for event in ("model", "verify", "metrics"):
        ev = [u for u in usage if u.get("event") == event and u.get("run") == run]
        if not ev:
            continue
        rows.append(
            {
                "stage": {"model": "generate (incl. loads)"}.get(event, event),
                "calls": len(ev),
                "hours": sum(u["wall_s"] for u in ev) / 3600.0,
                "units": units_for(ev, rates),
                "where": ", ".join(sorted({str(u.get("gpu_name") or "CPU") for u in ev})),
            }
        )
    return pd.DataFrame(rows)


def format_comparisons(comps: Sequence[Comparison], labels: Sequence[str]) -> str:
    """A text table: values per cell, then each cell minus the baseline with its CI."""
    rows = []
    for c in comps:
        row: dict[str, Any] = {"task": c.task, "metric": c.metric, "prompts": c.prompts}
        for label, v in zip(c.labels, c.values, strict=True):
            row[label] = v
        diffs = c.diffs or [(np.nan, np.nan, np.nan)] * (len(c.labels) - 1)
        for label, (d, lo, hi) in zip(c.labels[1:], diffs, strict=True):
            excl = "" if not np.isfinite(lo) else (" *" if lo > 0 or hi < 0 else "")
            row[f"{label} - {labels[0]}"] = _fmt(d, lo, hi) + excl
        rows.append(row)
    if not rows:
        return "(no verdicts or metric records yet)"
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.max_colwidth", 60):  # fmt: skip
        return pd.DataFrame(rows).to_string(index=False)


def render_pilot(
    run: str,
    samples: pd.DataFrame,
    verdicts: Sequence[Mapping[str, Any]],
    metric_records: Sequence[Mapping[str, Any]],
    usage: Sequence[Mapping[str, Any]],
    order: Sequence[str],
    decoders: Sequence[str],
    domains: Mapping[str, str],
    settings: MetricsSettings,
    rates: ComputeRates | None,
) -> str:
    """The pilot section of the report, as text to paste back."""
    labels = [samples.loc[samples.model == m, "label"].iloc[0] for m in order]
    lines = [f"== Run: {run} =="]
    lines.append("checkpoints: " + "; ".join(
        f"{lab}{' (baseline)' if i == 0 else ''}" for i, lab in enumerate(labels)))  # fmt: skip
    lines.append(f"samples {len(samples):,}; verdicts {len(verdicts):,}; metric records "
                 f"{len(metric_records):,}")  # fmt: skip
    cells = cell_table(samples, usage, run, rates)
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3g}".format):  # fmt: skip
        lines.append("-- throughput and cost per cell (hit_cap: share of samples at max_tokens) --")
        lines.append(cells.to_string(index=False))
        costs = stage_costs(usage, run, rates)
        lines.append("-- units by stage (logged; undercounts setup, idle and killed sessions) --")
        lines.append(costs.to_string(index=False) if len(costs) else "(no usage events)")
        total = costs.units.dropna().sum() if len(costs) else 0.0
        lines.append(f"total logged units: {total:.2f}")
    conf = f"{settings.aggregate.confidence:.0%}"
    for dec in decoders:
        # Only the models that ran this decoder (a model may run a subset, D-060).
        ran = set(samples.loc[samples.decoder == dec, "model"])
        dec_order = [m for m in order if m in ran]
        if not dec_order:
            continue
        dec_labels = [lab for m, lab in zip(order, labels, strict=True) if m in ran]
        comps = comparisons(samples, verdicts, metric_records, dec_order, domains, settings, dec)
        lines.append(
            f"-- {dec}: value [{conf} CI] per checkpoint, and the difference from "
            f"{dec_labels[0]} [{conf} paired CI over prompts]; * = CI excludes 0 --"
        )
        lines.append(format_comparisons(comps, dec_labels))
    if not verdicts or not metric_records:
        lines.append(
            "(pass@k and diversity need the run's verify and metrics jobs; until they are done "
            "only token entropy is compared)"
        )
    return "\n".join(lines)
