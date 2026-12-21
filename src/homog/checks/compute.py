"""Sanity checks after each model (D-066). Pure functions over records and verdicts.

Per task x decoder cell of one model:
  - empty: share of samples that generated nothing, or finished with a blank graded text
    (D-045, D-064). A sample cut at the budget inside its reasoning block has a blank answer
    too, but it counts as truncated, not empty (D-070): a long reasoning trace is not a format
    bug, so it must not stop the lineage;
  - truncated: share cut at the token budget (D-045); for the reasoning formats also the share
    cut inside the reasoning block, before any answer (`no_answer`);
  - extraction failed: share of samples with no gradable program or answer (code and math);
  - pass@k against the model card's number for the same checkpoint and benchmark, where
    configs/checks.yaml lists one.

A pass@k far below the card usually means a prompt-format bug, so that, an empty rate or an
extraction-failure rate at its `stop` threshold stops the lineage (the job queue holds its later
generation jobs). The pass@k rule uses the upper end of the bootstrap CI over prompts, so
sampling noise alone does not stop a lineage, and a run of fewer than `min_prompts_to_stop`
prompts (a --limit run) never does.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from homog.metrics.passk import bootstrap_pass_at_k
from homog.models.registry import REASONING_FORMATS

Level = Literal["ok", "warn", "stop"]
LEVELS: tuple[Level, ...] = ("ok", "warn", "stop")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Thresholds(_Strict):
    gap_warn: float = Field(0.05, ge=0)  # "within a few points" of the card
    gap_stop: float = Field(0.15, ge=0)  # CI upper end this far below the card: stop
    loose_gap_warn: float = Field(0.10, ge=0)  # a different benchmark variant or protocol
    loose_gap_stop: float = Field(0.25, ge=0)
    empty_warn: float = Field(0.02, ge=0, le=1)
    empty_stop: float = Field(0.50, ge=0, le=1)
    truncated_warn: float = Field(0.05, ge=0, le=1)  # D-045's flag rate
    extraction_warn: float = Field(0.05, ge=0, le=1)
    extraction_stop: float = Field(0.50, ge=0, le=1)
    min_prompts_to_stop: int = Field(20, ge=1)
    n_bootstrap: int = Field(2000, ge=100)


class CardReference(_Strict):
    """One number from a model card, for the checkpoint at the card's pinned revision."""

    model_id: str
    revision: str
    task: str
    k: int = Field(1, ge=1)  # pass@k
    value: float = Field(ge=0, le=1)
    match: Literal["exact", "loose"]  # loose: another benchmark variant or eval protocol
    card_row: str
    card_column: str
    note: str = ""


class ChecksConfig(_Strict):
    thresholds: Thresholds = Thresholds()
    references: tuple[CardReference, ...] = ()

    def references_for(self, model_id: str, revision: str, task: str) -> list[CardReference]:
        return [
            r
            for r in self.references
            if r.model_id == model_id and r.revision == revision and r.task == task
        ]


def load_checks_config(path: Path) -> ChecksConfig:
    with path.open(encoding="utf-8") as fh:
        return ChecksConfig.model_validate(yaml.safe_load(fh) or {})


@dataclass(frozen=True)
class Finding:
    level: Level
    task: str
    decoder: str
    what: str
    message: str


@dataclass
class Cell:
    task: str
    decoder: str
    prompt_format: str
    n_prompts: int = 0
    n_samples: int = 0
    empty: float = 0.0
    truncated: float = 0.0
    no_answer: float | None = None  # reasoning formats: cut before the reasoning block closed
    extraction_failed: float | None = None  # None: not verified (open-ended)
    passk: dict[int, tuple[float, float, float]] = field(default_factory=dict)  # k: est, lo, hi
    references: list[CardReference] = field(default_factory=list)


def cell_record(c: Cell) -> dict[str, object]:
    """A cell as plain JSON (its card references are pydantic models)."""
    return {**asdict(c), "references": [r.model_dump() for r in c.references]}


def _rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def build_cells(
    graded: Iterable[Mapping[str, Any]],
    verdicts: Iterable[Mapping[str, Any]],
    config: ChecksConfig,
    seed: int = 0,
) -> list[Cell]:
    """`graded`: generation records as graded (text cut, `truncated` set); `verdicts`: their
    verdict rows (code and math only)."""
    gen: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    ident: dict[tuple[str, str, str], tuple[str, str]] = {}
    for r in graded:
        key = (r["task"], r["decoding"]["name"], r["prompt_format"])
        gen[key].append(r)
        ident[key] = (r["model_id"], r["revision"])
    ver: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for v in verdicts:
        ver[(v["task"], v["decoding"], v["prompt_format"])].append(v)
    cells = []
    for key in sorted(gen):
        recs = gen[key]
        task, decoder, fmt = key
        cell = Cell(task, decoder, fmt, len({r["prompt_id"] for r in recs}), len(recs))
        blank = [not r["text"].strip() for r in recs]
        cut = [bool(r["truncated"]) for r in recs]
        whole = [bool(r.get("output_blank", b)) for r, b in zip(recs, blank, strict=True)]
        cell.empty = _rate([w or (b and not t) for w, b, t in zip(whole, blank, cut, strict=True)])
        cell.truncated = _rate(cut)
        if fmt in REASONING_FORMATS:
            cell.no_answer = _rate([b and t for b, t in zip(blank, cut, strict=True)])
        vs = ver.get(key, [])
        model_id, revision = ident[key]
        cell.references = config.references_for(model_id, revision, task) if vs else []
        if vs:
            cell.extraction_failed = _rate([v["status"] == "extraction_failed" for v in vs])
            per_prompt: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for v in vs:
                per_prompt[v["prompt_id"]][0] += 1
                per_prompt[v["prompt_id"]][1] += v["status"] == "pass"
            ns = [n for n, _ in per_prompt.values()]
            cs = [c for _, c in per_prompt.values()]
            ks = sorted({1, *(r.k for r in cell.references if r.k <= min(ns))})
            for p in bootstrap_pass_at_k(ns, cs, ks, config.thresholds.n_bootstrap, seed=seed):
                cell.passk[p.k] = (p.estimate, p.ci_low, p.ci_high)
        cells.append(cell)
    return cells


def _rate_finding(
    c: Cell, what: str, value: float, warn: float, stop: float | None, can_stop: bool, small: str
) -> Finding | None:
    if stop is not None and value >= stop and can_stop:
        return Finding("stop", c.task, c.decoder, what,
                       f"{what} {value:.0%} of samples (stop at {stop:.0%})")  # fmt: skip
    if value > warn:
        return Finding("warn", c.task, c.decoder, what,
                       f"{what} {value:.0%} of samples (warn above {warn:.0%}){small}")  # fmt: skip
    return None


def judge(cells: Sequence[Cell], t: Thresholds) -> list[Finding]:
    out: list[Finding] = []
    for c in cells:
        can_stop = c.n_prompts >= t.min_prompts_to_stop
        small = "" if can_stop else f" (only {c.n_prompts} prompts: cannot stop the lineage)"
        rates = [("empty", c.empty, t.empty_warn, t.empty_stop),
                 ("truncated", c.truncated, t.truncated_warn, None)]  # fmt: skip
        if c.extraction_failed is not None:
            rates.append(
                ("extraction failed", c.extraction_failed, t.extraction_warn, t.extraction_stop)
            )
        for what, value, warn_at, stop_at in rates:
            f = _rate_finding(c, what, value, warn_at, stop_at, can_stop, small)
            if f is not None:
                out.append(f)
        for ref in c.references:
            if ref.k not in c.passk:
                continue
            est, lo, hi = c.passk[ref.k]
            warn, stop = (
                (t.gap_warn, t.gap_stop)
                if ref.match == "exact"
                else (t.loose_gap_warn, t.loose_gap_stop)
            )
            gap = est - ref.value
            what = f"pass@{ref.k} vs card"
            text = (
                f"pass@{ref.k} {est:.3f} [{lo:.3f}, {hi:.3f}] vs card {ref.value:.3f} "
                f"({ref.card_row}, {ref.match}): gap {gap:+.3f}"
            )
            if hi < ref.value - stop and can_stop:
                out.append(Finding("stop", c.task, c.decoder, what,
                                   f"{text}; CI below the card by more than {stop:.2f}, "
                                   "a likely prompt-format bug"))  # fmt: skip
            elif abs(gap) > warn:
                msg = f"{text}; more than {warn:.2f} from the card{small}"
                out.append(Finding("warn", c.task, c.decoder, what, msg))
            else:
                out.append(Finding("ok", c.task, c.decoder, what, text))
    return out


def worst(findings: Sequence[Finding]) -> Level:
    return max((f.level for f in findings), key=LEVELS.index, default="ok")
