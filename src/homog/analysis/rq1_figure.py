"""The RQ1 figure (D-071): one metric, a column per domain. Top row: each lineage's value per
stage with its 95% bootstrap CI, stages aligned by role (homog.analysis.rq1.COLUMNS). Bottom row:
the change at each transition with the CI of the paired difference, drawn between the two
stages it joins. A dashed segment crosses a stage with no records.

Static image (PDF or PNG), light surface. Colors are the first categorical slots of the dataviz
reference palette (validated together for small multiples); text stays in the text inks.
matplotlib is imported here only, so the analysis runs without it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from homog.analysis.rq1 import COLUMN_LABELS, COLUMNS

SERIES = ("#257de0", "#f47230", "#00b894")  # categorical slots 1-3, fixed order
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
DOMAIN_LABELS = {"code": "Code (HumanEval+, MBPP+)", "math": "Math (MATH-500)",
                 "open_ended": "Open-ended (NoveltyBench)"}  # fmt: skip
LINEAGE_LABELS = {"olmo3_7b_instruct": "Olmo 3", "tulu3_8b": "Tulu 3",
                  "olmo3_7b_think": "Olmo 3 Think"}  # fmt: skip
SHORT = {"base": "Base", "warm start": "Think-SFT", "sft": "SFT", "dpo": "DPO", "rlvr": "RLVR"}


def _value_columns(levels: pd.DataFrame) -> tuple[str, str]:
    """('lc', label) when length control is defined for every row, else ('raw', label)."""
    if levels["lc"].notna().all():
        return "lc", "length-controlled"
    return "raw", "raw (length control n/a)"


def plot_attribution(
    levels: pd.DataFrame, transitions: pd.DataFrame, metric: str, out: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lv = levels[levels.metric == metric]
    tr = transitions[transitions.metric == metric]
    if lv.empty:
        raise ValueError(f"no RQ1 rows for metric {metric}")
    value, how = _value_columns(lv)
    delta = "delta_lc" if value == "lc" else "delta_raw"
    domains = [d for d in DOMAIN_LABELS if d in set(lv.domain)] + sorted(
        set(lv.domain) - set(DOMAIN_LABELS)
    )
    lineages = list(dict.fromkeys(lv.lineage))
    if len(lineages) > len(SERIES):
        raise ValueError(f"{len(lineages)} lineages; the figure validates {len(SERIES)} colors")
    color = dict(zip(lineages, SERIES, strict=False))
    xs = {c: i for i, c in enumerate(COLUMNS)}
    offset = {ln: (i - (len(lineages) - 1) / 2) * 0.09 for i, ln in enumerate(lineages)}

    plt.rcParams.update(
        {"font.size": 8, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT}
    )  # fmt: skip
    fig, axes = plt.subplots(2, len(domains), figsize=(2.6 * len(domains), 4.8), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 2]})  # fmt: skip
    # Bottom row: one slot per kind of transition, by target stage then source, so Tulu's
    # single Base -> SFT step stands beside Olmo's two halves of it.
    kinds = set()
    for r in tr.itertuples():
        cols = dict(zip(lv.stage[lv.lineage == r.lineage], lv.column[lv.lineage == r.lineage],
                        strict=True))  # fmt: skip
        kinds.add((cols[r.from_stage], cols[r.to_stage]))
    order = sorted(kinds, key=lambda k: (xs[k[1]], -xs[k[0]]))
    slot = {k: i for i, k in enumerate(order)}
    fig.patch.set_facecolor(SURFACE)
    more = lv.more_diverse.iloc[0]
    for col, domain in enumerate(domains):
        top, bottom = axes[0, col], axes[1, col]
        for ax in (top, bottom):
            ax.set_facecolor(SURFACE)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        bottom.axhline(0.0, color=TEXT_2, linewidth=0.8)
        for ln in lineages:
            g = lv[(lv.lineage == ln) & (lv.domain == domain)]
            if g.empty:
                continue
            x = np.array([xs[c] for c in g.column]) + offset[ln]
            y = g[value].to_numpy()
            err = np.abs(np.vstack([y - g[f"{value}_lo"], g[f"{value}_hi"] - y]))
            top.errorbar(x, y, yerr=err, color=color[ln], linestyle="none", marker="o",
                         markersize=5.5, markeredgecolor=SURFACE, markeredgewidth=1.0,
                         elinewidth=1.0, capsize=0, label=LINEAGE_LABELS.get(ln, ln),
                         zorder=3)  # fmt: skip
            if col == len(domains) - 1:  # direct labels at the line ends, last panel
                top.annotate(LINEAGE_LABELS.get(ln, ln), (x[-1], y[-1]), xytext=(6, 0),
                             textcoords="offset points", va="center", fontsize=6.5,
                             color=TEXT)  # fmt: skip
            t = tr[(tr.lineage == ln) & (tr.domain == domain)]
            stage_col = dict(zip(g.stage, g.column, strict=True))
            at = dict(zip(g.stage, zip(x, y, strict=True), strict=True))
            for r in t.itertuples():
                (x0, y0), (x1, y1) = at[r.from_stage], at[r.to_stage]
                top.plot([x0, x1], [y0, y1], color=color[ln], linewidth=1.5, zorder=2,
                         linestyle=(0, (2, 2)) if r.skipped else "-")  # fmt: skip
                a, b = stage_col[r.from_stage], stage_col[r.to_stage]
                mid = slot[(a, b)] + offset[ln]
                d = getattr(r, delta)
                lo, hi = getattr(r, f"{delta}_lo"), getattr(r, f"{delta}_hi")
                bottom.errorbar([mid], [d], yerr=[[d - lo], [hi - d]], color=color[ln],
                                marker="D" if r.skipped else "o", markersize=5.5,
                                markeredgecolor=SURFACE, markeredgewidth=1.0, elinewidth=1.0,
                                capsize=0, linestyle="none")  # fmt: skip
        top.set_title(DOMAIN_LABELS.get(domain, domain), color=TEXT, fontsize=8.5)
        top.set_xticks(range(len(COLUMNS)))
        top.set_xticklabels([COLUMN_LABELS[c] for c in COLUMNS], fontsize=6.5)
        top.set_xlim(-0.4, len(COLUMNS) - 0.4)
        bottom.set_xlim(-0.6, len(order) - 0.4)
        if col == 0:
            top.set_ylabel(f"{metric}, {how}\n({more} = more diverse)")
            bottom.set_ylabel("change at\ntransition")
    for ax in axes[1]:
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{SHORT[a]} → {SHORT[b]}" for a, b in order], fontsize=6,
                           rotation=35, ha="right", rotation_mode="anchor")  # fmt: skip
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(lineages), frameon=False,
               bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out
