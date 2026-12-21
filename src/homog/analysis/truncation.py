"""Truncation status, rerun queue and the rerun comparison (the author's Q-001 decision, D-045).

- `scan_run` reads a generation run's complete shards one unit at a time and gives each
  model x format x task x decoder cell its truncation rate, by the same rule as the verdicts
  (homog.verify.truncation), and its truncated prompts. NoveltyBench is included.
- A cell above `flag_rate` is flagged. `plan_reruns` turns flagged cells into experiment
  configs that rerun only their truncated prompts at a larger budget: one config per model
  and budget, all under one run name, `<run>_rerun`. The same prompt seeds are used, so a
  deterministic backend continues the original samples past the old cutoff.
- `with_reruns` puts a rerun's verdicts in place of the original samples of those prompts
  (n per prompt unchanged), and `passk_comparison` gives pass@k both ways, so both results can
  be reported when they differ.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from homog.analysis.verdict_summary import KEYS, cell_key, passk_table
from homog.generate.config import ExperimentConfig, ModelRef, TaskRef
from homog.generate.plan import context_length, resolve_model
from homog.generate.shards import completed_shard_files, read_jsonl
from homog.models.registry import ModelRegistry
from homog.verify.config import GradingSettings, PassAtKSettings, TruncationSettings
from homog.verify.stage import GenUnit, discover_units
from homog.verify.truncation import graded_text

RERUN_SUFFIX = "_rerun"


def rerun_name(run: str) -> str:
    return f"{run}{RERUN_SUFFIX}"


# --- status of a generation run ---------------------------------------------------------------


@dataclass(frozen=True)
class TruncatedPrompt:
    prompt_id: str
    n_truncated: int  # of its k samples
    max_tokens: int  # its budget in the run
    n_input_tokens: int


@dataclass(frozen=True)
class CellStatus:
    """One generation unit: a model in one format, on one task split, under one decoder."""

    unit: GenUnit
    model_id: str
    revision: str
    prompt_format: str
    task: str
    split: str
    samples: int
    prompts: int
    truncated: int
    stop_cut: int  # base few-shot samples cut at a stop sequence when graded
    max_input_tokens: int  # over all its prompts
    truncated_prompts: tuple[TruncatedPrompt, ...]  # in run order

    @property
    def rate(self) -> float:
        return self.truncated / self.samples if self.samples else 0.0

    def flagged(self, flag_rate: float) -> bool:
        return self.rate > flag_rate


def scan_unit(unit: GenUnit, grading: GradingSettings) -> CellStatus | None:
    """Truncation in one unit's complete shards; None if it has none yet."""
    samples = truncated = stop_cut = max_input = 0
    prompts: dict[str, list[int]] = {}  # prompt -> [truncated samples, budget, input tokens]
    first: Mapping[str, Any] | None = None
    for path in completed_shard_files(unit.path):
        for r in read_jsonl(path):
            first = first or r
            g = graded_text(r, grading.extra_stops(r["task"]))
            entry = prompts.setdefault(
                r["prompt_id"], [0, r["decoding"]["max_tokens"], r["n_input_tokens"]]
            )
            entry[0] += g.truncated
            samples += 1
            truncated += g.truncated
            stop_cut += g.stop_cut is not None
            max_input = max(max_input, r["n_input_tokens"])
    if first is None:
        return None
    return CellStatus(
        unit=unit,
        model_id=first["model_id"],
        revision=first["revision"],
        prompt_format=first["prompt_format"],
        task=first["task"],
        split=first["split"],
        samples=samples,
        prompts=len(prompts),
        truncated=truncated,
        stop_cut=stop_cut,
        max_input_tokens=max_input,
        truncated_prompts=tuple(
            TruncatedPrompt(pid, n, budget, n_in) for pid, (n, budget, n_in) in prompts.items() if n
        ),
    )


def scan_run(root: Path, run: str, grading: GradingSettings) -> list[CellStatus]:
    return [c for u in discover_units(root, run) if (c := scan_unit(u, grading)) is not None]


def status_table(cells: Sequence[CellStatus], flag_rate: float) -> pd.DataFrame:
    rows = [
        {
            "model": c.unit.model_dir,
            "task": c.unit.task_dir,
            "decoder": c.unit.decoding,
            "samples": c.samples,
            "truncated": c.truncated,
            "truncation_rate": round(c.rate, 3),
            "flag": "FLAG" if c.flagged(flag_rate) else "",
            "truncated_prompts": len(c.truncated_prompts),
            "stop_cut": c.stop_cut,
        }
        for c in cells
    ]
    return pd.DataFrame(rows)


# --- rerun queue --------------------------------------------------------------------------


@dataclass(frozen=True)
class Rerun:
    """One queued rerun config: one model of the run, one budget."""

    file_name: str
    config: ExperimentConfig
    cells: tuple[CellStatus, ...]  # the flagged cells it reruns
    n_prompts: int  # prompt ids across its tasks


def _model_dirs(config: ExperimentConfig, models: ModelRegistry) -> dict[str, tuple[int, str]]:
    """Output directory name -> (index of the model in the config, prompt format)."""
    out = {}
    for i, ref in enumerate(config.models):
        spec = resolve_model(ref, models)
        for fmt in spec.formats:
            out[spec.slug_for(fmt)] = (i, fmt)
    return out


def _rerun_ref(ref: ModelRef, run_formats: Sequence[str], formats: set[str]) -> ModelRef:
    """The config's model entry, restricted to the formats that need a rerun. Its own budgets
    and context length (D-070) are dropped: the rerun's budget and context apply."""
    data = {**ref.model_dump(mode="json"), "max_new_tokens": None, "max_model_len": None}
    if set(run_formats) != formats:
        (fmt,) = formats
        data |= {"prompt_format": fmt, "base_format_control": False}
    return ModelRef.model_validate(data)


def plan_reruns(
    config: ExperimentConfig,
    cells: Sequence[CellStatus],
    models: ModelRegistry,
    settings: TruncationSettings,
) -> tuple[list[Rerun], list[str]]:
    """Rerun configs for the flagged cells, and notes on flagged cells left out."""
    dirs = _model_dirs(config, models)
    notes: list[str] = []
    groups: dict[tuple[int, int], list[tuple[CellStatus, list[TruncatedPrompt]]]] = defaultdict(
        list
    )
    for c in cells:
        if not c.flagged(settings.flag_rate):
            continue
        label = str(c.unit.rel)
        if c.unit.model_dir not in dirs:
            notes.append(f"{label}: model not in {config.name}'s config; not queued")
            continue
        budget = settings.rerun_max_new_tokens.get(c.task)
        if budget is None:
            notes.append(f"{label}: no rerun budget for {c.task} in verify.yaml; not queued")
            continue
        larger = [p for p in c.truncated_prompts if p.max_tokens < budget]
        if len(larger) < len(c.truncated_prompts):
            notes.append(
                f"{label}: {len(c.truncated_prompts) - len(larger)} truncated prompts already "
                f"had a budget >= {budget}; not queued"
            )
        if larger:
            groups[(dirs[c.unit.model_dir][0], budget)].append((c, larger))

    reruns = []
    for (index, budget), members in sorted(groups.items()):
        ref = config.models[index]
        spec = resolve_model(ref, models)
        formats = {dirs[c.unit.model_dir][1] for c, _ in members}
        decoders = [d for d in config.decoders if any(c.unit.decoding == d for c, _ in members)]
        ids: dict[tuple[str, str], dict[str, None]] = defaultdict(dict)  # ordered sets
        for c, prompts in members:
            ids[(c.task, c.split)].update(dict.fromkeys(p.prompt_id for p in prompts))
        # Every unit the rerun will write (formats x tasks x decoders) sets the context length.
        rerun_dirs = {spec.slug_for(f) for f in formats}
        tasks = {c.unit.task_dir for c, _ in members}
        longest = max(
            c.max_input_tokens
            for c in cells
            if c.unit.model_dir in rerun_dirs and c.unit.task_dir in tasks
        )
        data = {
            **config.model_dump(mode="json"),
            "name": rerun_name(config.name),
            "max_new_tokens": budget,
            "max_model_len": max(context_length(config, spec), longest + budget),
            "decoders": decoders,
            "models": [_rerun_ref(ref, spec.formats, formats).model_dump(mode="json")],
            "tasks": [
                TaskRef(task=task, split=split, prompt_ids=tuple(pids)).model_dump(mode="json")
                for (task, split), pids in sorted(ids.items())
            ],
        }
        reruns.append(
            Rerun(
                file_name=f"{spec.slug}__max{budget}.yaml",
                config=ExperimentConfig.model_validate(data),
                cells=tuple(c for c, _ in members),
                n_prompts=sum(len(p) for p in ids.values()),
            )
        )
    return reruns, notes


def rerun_yaml(rerun: Rerun, run: str) -> str:
    """The queued config as YAML, with a header saying where it came from."""
    c = rerun.config
    header = [
        f"# Rerun queued by scripts/status.py (D-045): the truncated prompts of run {run}'s",
        f"# flagged cells, at max_new_tokens {c.max_new_tokens}. max_model_len {c.max_model_len}",
        "# fits the longest input of these units plus that budget. Cells:",
        *(
            f"#   {cell.unit.rel}: {cell.truncated}/{cell.samples} samples truncated "
            f"({cell.rate:.1%}) in {len(cell.truncated_prompts)} of {cell.prompts} prompts"
            for cell in rerun.cells
        ),
    ]
    body = yaml.safe_dump(
        c.model_dump(mode="json", exclude_none=True), sort_keys=False, width=100, allow_unicode=True
    )
    return "\n".join(header) + "\n" + body


# --- comparison after the rerun -------------------------------------------------------------------


@dataclass(frozen=True)
class Substitution:
    cell: tuple[str, str, str, str]
    truncation_rate: float
    truncated_prompts: int
    replaced: int  # prompts whose samples now come from the rerun
    still_truncated: int  # rerun samples of those prompts that hit the larger budget too


def with_reruns(
    original: Sequence[Mapping[str, Any]],
    rerun: Sequence[Mapping[str, Any]],
    flag_rate: float,
) -> tuple[list[Mapping[str, Any]], list[Substitution]]:
    """Verdicts with the truncated prompts of flagged cells taken from the rerun.

    A prompt is replaced only when the rerun has as many samples of it as the original, so n
    per prompt never changes; the rest of the cell is untouched.
    """
    by_cell: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for v in original:
        by_cell[cell_key(v)].append(v)
    new: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for v in rerun:
        new[(*cell_key(v), v["prompt_id"])].append(v)

    out: list[Mapping[str, Any]] = []
    subs = []
    for key, rows in by_cell.items():
        rate = sum(v["truncated"] for v in rows) / len(rows)
        if rate <= flag_rate:
            out.extend(rows)
            continue
        n: dict[str, int] = defaultdict(int)
        for v in rows:
            n[v["prompt_id"]] += 1
        hit = {v["prompt_id"] for v in rows if v["truncated"]}
        swap = {p for p in hit if len(new.get((*key, p), [])) == n[p]}
        out.extend(v for v in rows if v["prompt_id"] not in swap)
        replacement = [v for p in sorted(swap) for v in new[(*key, p)]]
        out.extend(replacement)
        subs.append(
            Substitution(
                cell=key,  # type: ignore[arg-type]
                truncation_rate=rate,
                truncated_prompts=len(hit),
                replaced=len(swap),
                still_truncated=sum(v["truncated"] for v in replacement),
            )
        )
    return out, subs


def passk_comparison(
    original: Iterable[Mapping[str, Any]],
    substituted: Iterable[Mapping[str, Any]],
    settings: PassAtKSettings,
    ks: Iterable[int] | None = None,
    cells: Iterable[tuple[str, str, str, str]] | None = None,
) -> pd.DataFrame:
    """pass@k per cell (all, or only `cells`) as run and with reruns; `differs` when the rerun
    estimate lies outside the original's confidence interval (the original is the primary
    result; a rerun CI can collapse to a point on few prompts)."""
    ks = list(ks) if ks is not None else None
    if cells is not None:
        keep = set(cells)
        original = [v for v in original if cell_key(v) in keep]
        substituted = [v for v in substituted if cell_key(v) in keep]
    a = passk_table(original, settings, ks)
    b = passk_table(substituted, settings, ks)
    if a.empty:
        return a.assign(differs=pd.Series(dtype=bool))
    cols = ["pass_at_k", "ci_low", "ci_high"]
    out = a.merge(b[[*KEYS, "k", *cols]], on=[*KEYS, "k"], suffixes=("", "_rerun"))
    out["differs"] = (out["pass_at_k_rerun"] < out["ci_low"]) | (
        out["pass_at_k_rerun"] > out["ci_high"]
    )
    return out
