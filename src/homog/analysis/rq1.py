"""RQ1 stage attribution (D-071): each lineage's diversity per stage and the change at each
transition, per domain, with paired bootstrap CIs.

Chains come from configs/models.yaml (`chain:`). Olmo 3 Instruct has five stages, base ->
Think-SFT -> Instruct-SFT -> Instruct-DPO -> Instruct, so its SFT step splits into two
transitions: base -> Think-SFT (the warm start, D-029, D-069) and Think-SFT -> Instruct-SFT.
Tulu 3 has four, base -> SFT -> DPO -> RLVR.

A stage's samples are the metric records of any run given with its lineage, stage and own prompt
format; failing those, the records with its model id, revision and format under another
lineage label (the Think chain's Think-SFT is the core run's warm start). Stage labels come
first because in the CPU smoke run every stage is the same tiny model. Domains pool their
tasks (code = HumanEval+ and MBPP+), with prompts keyed by (task, prompt id).

Per lineage x domain x decoder x metric, the panel is the prompts on which the metric is
defined in every stage of the chain that has records (a paired design, as in
homog.analysis.diversity_summary). Values are raw and length-controlled means (ANCOVA on log
length, D-051) with percentile bootstrap CIs over prompts; one bootstrap draw is shared by every
stage, so a transition's CI is the CI of the paired difference. `share` is a transition's part
of the whole chain's change (last stage - first), a point estimate. A stage with no records is
left out and the transition across it says so (`skipped`); it is never interpolated.

Answer-level metrics read the graded text, after </think> for the reasoning formats (D-070);
`token_entropy` and the `full_*` appendix view read the whole output, reasoning included.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from homog.analysis.diversity_summary import estimate
from homog.metrics.config import MetricsSettings
from homog.metrics.prompt_metrics import metric_catalog
from homog.models.registry import ModelRegistry

# Figure columns: stages of different chains line up by their role.
COLUMNS: tuple[str, ...] = ("base", "warm start", "sft", "dpo", "rlvr")
COLUMN_LABELS = {"base": "Base", "warm start": "Think-SFT\n(warm start)", "sft": "SFT",
                 "dpo": "DPO", "rlvr": "RLVR\n(final)"}  # fmt: skip


@dataclass(frozen=True)
class ChainStage:
    lineage: str
    stage: str
    display: str
    model_id: str
    revision: str
    prompt_format: str
    column: str

    @property
    def keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Its records' keys: by stage label first, then by checkpoint."""
        return ((self.lineage, self.stage, self.prompt_format),
                (self.model_id, self.revision, self.prompt_format))  # fmt: skip


def chain_stages(registry: ModelRegistry, lineage: str) -> list[ChainStage]:
    """The lineage's RQ1 chain, in order. An sft stage followed by another sft stage is the
    warm start's column."""
    lin = registry.lineages[lineage]
    if not lin.chain:
        raise ValueError(f"lineage {lineage} has no `chain` in models.yaml")
    entries = [lin.stage(s) for s in lin.chain]
    kinds = [e.kind for e in entries]
    out = []
    for i, e in enumerate(entries):
        if e.kind not in ("base", "sft", "dpo", "rlvr"):
            raise ValueError(f"{lineage}/{e.stage}: kind {e.kind} has no RQ1 column")
        column = "warm start" if e.kind == "sft" and "sft" in kinds[i + 1 :] else e.kind
        out.append(ChainStage(lineage, e.stage, e.display_name or e.stage, e.model_id,
                              e.revision, e.prompt_format, column))  # fmt: skip
    return out


Cells = dict[tuple[str, tuple[str, ...]], dict[tuple[str, str], Mapping[str, Any]]]


def _cells(records: Iterable[Mapping[str, Any]], domains: Mapping[str, str], decoder: str) -> Cells:
    """(domain, key) -> {(task, prompt_id): record}, under both of ChainStage.keys' forms."""
    out: Cells = {}
    for r in records:
        if r["decoding"] != decoder:
            continue
        task = str(r["task"])
        if task not in domains:
            raise ValueError(f"task {task} has no domain in datasets.yaml")
        fmt = str(r["prompt_format"])
        for key in ((str(r["lineage"]), str(r["stage"]), fmt),
                    (str(r["model_id"]), str(r["revision"]), fmt)):  # fmt: skip
            out.setdefault((domains[task], key), {})[(task, str(r["prompt_id"]))] = r
    return out


def _panel(cells: Cells, domain: str, stage: ChainStage) -> dict[tuple[str, str], Any] | None:
    for key in stage.keys:
        if (domain, key) in cells:
            return cells[(domain, key)]
    return None


def _ci(draws: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def attribution(
    records: Iterable[Mapping[str, Any]],
    chains: Sequence[Sequence[ChainStage]],
    domains: Mapping[str, str],
    settings: MetricsSettings,
    decoder: str = "native",
    metrics: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(levels, transitions): one row per lineage x domain x metric x stage, and per transition
    between consecutive stages that have records."""
    catalog = metric_catalog(settings)
    agg = settings.aggregate
    cells = _cells(records, domains, decoder)
    levels, transitions = [], []
    for chain in chains:
        for domain in sorted({d for d, _ in cells}):
            found = {s.stage: _panel(cells, domain, s) for s in chain}
            present = [s for s in chain if found[s.stage] is not None]
            missing = [s for s in chain if found[s.stage] is None]
            if len(present) < 2:
                continue
            panels = [found[s.stage] for s in present]
            names = {m for p in panels for r in p.values() for m in r["metrics"]}
            for name in [m for m in catalog if m in names and (metrics is None or m in metrics)]:
                info = catalog[name]
                ids = sorted(set.intersection(*(set(p) for p in panels)))
                ids = [i for i in ids if all(
                    p[i]["metrics"].get(name) is not None
                    and (p[i].get(info.covariate) or 0) > 0
                    for p in panels)]  # fmt: skip
                if not ids:
                    continue
                y = np.array([[p[i]["metrics"][name] for p in panels] for i in ids], float)
                x = np.array([[p[i][info.covariate] for p in panels] for i in ids], float)
                est = estimate(y, x, agg)
                base = {"lineage": chain[0].lineage, "domain": domain, "decoder": decoder,
                        "metric": name, "family": info.family, "more_diverse": info.direction,
                        "prompts": len(ids)}  # fmt: skip
                for j, s in enumerate(present):
                    levels.append({**base, "stage": s.stage, "display": s.display,
                                   "column": s.column, "prompt_format": s.prompt_format,
                                   "raw": est.raw[j], "raw_lo": est.raw_ci[0, j],
                                   "raw_hi": est.raw_ci[1, j], "lc": est.adjusted[j],
                                   "lc_lo": est.adjusted_ci[0, j],
                                   "lc_hi": est.adjusted_ci[1, j],
                                   "mean_length": float(x[:, j].mean())})  # fmt: skip
                total_raw = est.raw[-1] - est.raw[0]
                total_lc = est.adjusted[-1] - est.adjusted[0]
                for j in range(1, len(present)):
                    a, b = present[j - 1], present[j]
                    skipped = [s.display for s in missing if chain.index(a) < chain.index(s)
                               < chain.index(b)]  # fmt: skip
                    assert est.raw_draws is not None
                    d_raw = est.raw[j] - est.raw[j - 1]
                    lo, hi = _ci(est.raw_draws[:, j] - est.raw_draws[:, j - 1], agg.confidence)
                    row = {**base, "transition": f"{a.display} -> {b.display}",
                           "from_stage": a.stage, "to_stage": b.stage,
                           "skipped": ", ".join(skipped), "delta_raw": d_raw,
                           "delta_raw_lo": lo, "delta_raw_hi": hi,
                           "share_raw": d_raw / total_raw if total_raw else np.nan}  # fmt: skip
                    if est.adjusted_draws is not None:
                        d_lc = est.adjusted[j] - est.adjusted[j - 1]
                        draws = est.adjusted_draws[:, j] - est.adjusted_draws[:, j - 1]
                        lo, hi = _ci(draws, agg.confidence)
                        row |= {"delta_lc": d_lc, "delta_lc_lo": lo, "delta_lc_hi": hi,
                                "share_lc": d_lc / total_lc if total_lc else np.nan}  # fmt: skip
                    else:
                        row |= {"delta_lc": np.nan, "delta_lc_lo": np.nan,
                                "delta_lc_hi": np.nan, "share_lc": np.nan}  # fmt: skip
                    transitions.append(row)
    return pd.DataFrame(levels), pd.DataFrame(transitions)


def print_attribution(levels: pd.DataFrame, transitions: pd.DataFrame) -> None:
    if levels.empty:
        print("no lineage has two stages with metric records")
        return

    def ci(v: float, lo: float, hi: float) -> str:
        return "n/a" if np.isnan(v) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"

    for (lineage, domain, metric), g in levels.groupby(["lineage", "domain", "metric"],
                                                       sort=False):  # fmt: skip
        more = g.more_diverse.iloc[0]
        print(f"\n== {lineage} / {domain} / {metric} ({more} = more diverse; "
              f"{g.prompts.iloc[0]} paired prompts, decoder {g.decoder.iloc[0]}) ==")  # fmt: skip
        for r in g.itertuples():
            print(f"  {r.display:16s} raw {ci(r.raw, r.raw_lo, r.raw_hi):26s} "
                  f"length-controlled {ci(r.lc, r.lc_lo, r.lc_hi)}")  # fmt: skip
        t = transitions[(transitions.lineage == lineage) & (transitions.domain == domain)
                        & (transitions.metric == metric)]  # fmt: skip
        for r in t.itertuples():
            gap = f" (no records: {r.skipped})" if r.skipped else ""
            share = "" if np.isnan(r.share_lc) else f", {r.share_lc:+.0%} of the chain's change"
            print(f"  {r.transition + gap:40s} delta raw "
                  f"{ci(r.delta_raw, r.delta_raw_lo, r.delta_raw_hi):26s} length-controlled "
                  f"{ci(r.delta_lc, r.delta_lc_lo, r.delta_lc_hi)}{share}")  # fmt: skip
