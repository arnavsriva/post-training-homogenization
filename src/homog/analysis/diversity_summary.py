"""Diversity metrics aggregated over prompts: raw and length-controlled, with bootstrap CIs
(D-046, D-051).

Comparison groups. Cells (model x format x task x decoder) are compared within a group of the
same task and decoder. For each metric, a group uses the prompts on which the metric is defined
in every one of its cells (a paired design: a strategy metric needs >= 2 correct samples in
every cell). `coverage` is that share of the group's prompts.

Raw value: the mean over those prompts. Length-controlled value: an ANCOVA-adjusted mean.
With x = log(mean characters of the texts the metric saw; homog.metrics.prompt_metrics) and
y the metric, per prompt p and cell c,

    y_pc = a_p + b_c + g * x_pc + e_pc,

fit by least squares (prompt and cell fixed effects; g is the within-cell slope of the metric on
log length, identified by how a prompt's length departs from its cell's and its prompt's
typical length). The adjusted value of cell c is mean_p(y_pc) - g * (mean_p(x_pc) - mean(x)):
the cell's mean at the group's average log length. With one cell, it equals the raw mean.
CIs: percentile bootstrap that resamples prompts with replacement, the same draw for every cell
of a group (so differences between cells keep their pairing), refitting g each time.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from homog.analysis.run_summary import load_records
from homog.metrics.config import AggregateSettings, MetricsSettings
from homog.metrics.prompt_metrics import metric_catalog

GROUP = ["task", "decoder"]
CELL = ["model", "format"]


def load_metric_records(metric_run_dir: Path) -> list[dict[str, Any]]:
    """Metric records of every shard the unit manifests list as complete."""
    return load_records(metric_run_dir)


def _cell(r: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        f"{r['task']}-{r['split']}",
        r["decoding"],
        f"{r['model_id']}@{r['revision'][:12]}",
        r["prompt_format"],
    )


@dataclass(frozen=True)
class Estimate:
    raw: np.ndarray  # per cell
    raw_ci: np.ndarray  # (2, cells)
    adjusted: np.ndarray
    adjusted_ci: np.ndarray
    slope: float
    slope_ci: tuple[float, float]
    length_df: int  # residual degrees of freedom of the length-control fit
    # bootstrap draws (n_bootstrap x cells), for CIs of differences between cells (pilot report)
    raw_draws: np.ndarray | None = None
    adjusted_draws: np.ndarray | None = None  # None when length control is n/a


def _fit(w: np.ndarray, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, ...]:
    """Raw means, adjusted means and slopes for prompt-weight rows w (B, P); y, x are (P, C)."""
    total = w.sum(axis=1, keepdims=True)  # (B, 1); = P
    a = x - x.mean(axis=1, keepdims=True)
    b = y - y.mean(axis=1, keepdims=True)
    m = w @ a / total  # (B, C)
    n = w @ b / total
    num = (w @ (a * b) - total * m * n).sum(axis=1)
    den = (w @ (a * a) - total * m * m).sum(axis=1)
    ok = den > 1e-12  # one cell, or no length variation left: no slope, adjusted = raw
    slope = np.where(ok, num / np.where(ok, den, 1.0), 0.0)
    raw = w @ y / total
    xbar = w @ x / total
    adjusted = raw - slope[:, None] * (xbar - xbar.mean(axis=1, keepdims=True))
    return raw, adjusted, slope


def estimate(y: np.ndarray, length: np.ndarray, settings: AggregateSettings) -> Estimate:
    """Raw and length-controlled cell means of a balanced (prompts x cells) panel."""
    y = np.asarray(y, dtype=float)
    x = np.log(np.asarray(length, dtype=float))
    p = y.shape[0]
    if p == 0:
        raise ValueError("no prompts")
    raw, adjusted, slope = _fit(np.ones((1, p)), y, x)
    cells = y.shape[1]
    df = (p - 1) * (cells - 1) - 1
    controlled = cells == 1 or df >= settings.min_length_df  # one cell: adjusted = raw
    rng = np.random.default_rng(settings.seed)
    alpha = (1.0 - settings.confidence) / 2.0
    draws_raw, draws_adj, draws_slope = [], [], []
    for start in range(0, settings.n_bootstrap, 1000):
        size = min(1000, settings.n_bootstrap - start)
        w = rng.multinomial(p, np.full(p, 1.0 / p), size=size).astype(float)
        r, a, s = _fit(w, y, x)
        draws_raw.append(r)
        draws_adj.append(a)
        draws_slope.append(s)
    q = [alpha, 1.0 - alpha]
    all_raw = np.concatenate(draws_raw)
    raw_ci = np.quantile(all_raw, q, axis=0)
    if not controlled:
        nan = np.full(cells, np.nan)
        return Estimate(raw[0], raw_ci, nan, np.stack([nan, nan]), np.nan, (np.nan, np.nan), df,
                        raw_draws=all_raw)  # fmt: skip
    s_lo, s_hi = np.quantile(np.concatenate(draws_slope), q)
    all_adj = np.concatenate(draws_adj)
    return Estimate(
        raw=raw[0],
        raw_ci=raw_ci,
        adjusted=adjusted[0],
        adjusted_ci=np.quantile(all_adj, q, axis=0),
        slope=float(slope[0]) if cells > 1 else np.nan,
        slope_ci=(float(s_lo), float(s_hi)) if cells > 1 else (np.nan, np.nan),
        length_df=df,
        raw_draws=all_raw,
        adjusted_draws=all_adj,
    )


def metrics_report(
    records: Iterable[Mapping[str, Any]],
    settings: MetricsSettings,
    metrics: Sequence[str] | None = None,
) -> pd.DataFrame:
    """One row per group x metric x cell: raw and length-controlled values with CIs.

    `defined` counts the prompts on which the metric is defined in that cell; `prompts`, those
    where it is defined in every cell of the group (the paired set the values average over).
    A metric the task computes but that is never defined in every cell (for example strategy
    counts when some cell has < 2 correct samples on every prompt) gets rows with prompts = 0
    and NaNs, so that its absence shows in the report.
    """
    catalog = metric_catalog(settings)
    per_cell: dict[tuple[str, ...], dict[str, Mapping[str, Any]]] = {}
    for r in records:
        per_cell.setdefault(_cell(r), {})[r["prompt_id"]] = r
    # D-079: the share of each cell's samples with no answer, left out of answer-level views
    no_answer = {
        c: sum(r.get("n_no_answer", 0) for r in rs.values())
        / max(1, sum(r.get("n_samples", 0) for r in rs.values()))
        for c, rs in per_cell.items()
    }
    groups: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    for key in sorted(per_cell):
        groups.setdefault(key[:2], []).append(key)
    rows = []
    for (task, decoder), cells in groups.items():
        all_prompts = sorted({pid for c in cells for pid in per_cell[c]})
        present = {name for c in cells for r in per_cell[c].values() for name in r["metrics"]}
        for name in [m for m in catalog if m in present and (metrics is None or m in metrics)]:
            info = catalog[name]
            prompts = [
                pid
                for pid in all_prompts
                if all(
                    pid in per_cell[c]
                    and per_cell[c][pid]["metrics"].get(name) is not None
                    and (per_cell[c][pid].get(info.covariate) or 0) > 0
                    for c in cells
                )
            ]
            defined = [
                sum(r["metrics"].get(name) is not None for r in per_cell[c].values()) for c in cells
            ]
            if prompts:
                y = np.array([[per_cell[c][p]["metrics"][name] for c in cells] for p in prompts])
                length = np.array(
                    [[per_cell[c][p][info.covariate] for c in cells] for p in prompts]
                )
                est = estimate(y, length, settings.aggregate)
                chars = length.mean(axis=0)
            else:
                nan = np.full(len(cells), np.nan)
                est = Estimate(nan, np.stack([nan, nan]), nan, np.stack([nan, nan]), np.nan,
                               (np.nan, np.nan), -1)  # fmt: skip
                chars = nan
            for j, c in enumerate(cells):
                rows.append(
                    {
                        "task": task,
                        "decoder": decoder,
                        "model": c[2],
                        "format": c[3],
                        "metric": name,
                        "family": info.family,
                        "more_diverse": info.direction,
                        "defined": defined[j],
                        "prompts": len(prompts),
                        "coverage": len(prompts) / len(all_prompts),
                        "raw": est.raw[j],
                        "raw_lo": est.raw_ci[0, j],
                        "raw_hi": est.raw_ci[1, j],
                        "length_controlled": est.adjusted[j],
                        "lc_lo": est.adjusted_ci[0, j],
                        "lc_hi": est.adjusted_ci[1, j],
                        "mean_chars": float(chars[j]),
                        "no_answer_share": no_answer[c],
                        "slope_per_log_char": est.slope,
                        "slope_lo": est.slope_ci[0],
                        "slope_hi": est.slope_ci[1],
                        "length_df": est.length_df,
                    }
                )
    return pd.DataFrame(rows)


def _ci(v: float, lo: float, hi: float) -> str:
    return "n/a" if np.isnan(v) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def print_report(report: pd.DataFrame) -> None:
    """Per task x decoder group: one row per metric and cell, raw and length-controlled."""
    if report.empty:
        print("no metric records")
        return
    for (task, decoder), g in report.groupby(GROUP, sort=True):
        print(f"\n=== {task} / {decoder}")
        out = pd.DataFrame(
            {
                "metric": g["metric"],
                "more diverse": g["more_diverse"],
                "cell": g["model"].str.split("/").str[-1] + " " + g["format"],
                "paired/defined": g["prompts"].astype(str) + "/" + g["defined"].astype(str),
                "raw [95% CI]": [_ci(*v) for v in zip(g.raw, g.raw_lo, g.raw_hi, strict=True)],
                "length-controlled [95% CI]": [
                    _ci(*v) for v in zip(g.length_controlled, g.lc_lo, g.lc_hi, strict=True)
                ],
                "chars": [("n/a" if np.isnan(v) else f"{v:.0f}") for v in g["mean_chars"]],
                "no answer": [f"{v:.1%}" for v in g["no_answer_share"]],
                "slope/log-char": [
                    ("n/a" if np.isnan(v) else f"{v:.3f}") for v in g["slope_per_log_char"]
                ],
            }
        )
        with pd.option_context("display.width", 250, "display.max_columns", 20,
                               "display.max_colwidth", 40):  # fmt: skip
            print(out.to_string(index=False))
    print(
        "\npaired/defined: prompts where the metric is defined in every cell of the group / in"
        " this cell. Length control: ANCOVA on log characters with prompt and cell effects"
        " (D-051); n/a when the fit has too few residual degrees of freedom. no answer: the"
        " cell's share of samples with a blank answer, left out of the answer-level metrics"
        " (D-079)."
    )
