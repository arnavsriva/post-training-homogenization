"""The verification stage: read generation shards, write verdict shards (D-043).

Layout: every generation unit `<root>/<run>/<model>/<task>/<decoder>/` gets a verdict unit at
the same relative path under `<root>/verdicts/`, with `shard_NNNN.jsonl` holding one verdict
per sample of generation shard NNNN, in the same order, and its own `manifest.json`.

Resume follows the generation engine (D-039): files are written to a temporary name and
renamed, a shard counts as done only when the manifest lists it with the expected prompt ids
and file sizes, and finished shards are skipped, so re-running is a no-op. A verdict shard also
records the sha256 of the generation shard it judged; if that shard is later rewritten (a
--limit run extended), its verdicts are redone. The unit's fingerprint holds the verifier
version and settings, the dataset revision and the generation fingerprint; a different one is
refused unless --recompute deletes the unit's verdicts first.

Only generation shards the generation manifest lists as complete are read, one shard at a
time, so a run still generating on another machine can be verified as it goes.

Before a verifier sees a sample, the truncation policy (D-045, homog.verify.truncation) cuts
base few-shot text at its first stop sequence and decides whether the sample is truncated;
after, a truncated sample with nothing gradable becomes `truncated_no_answer`.
"""

from __future__ import annotations

import json
import logging
import platform
import shutil
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from homog.generate.config import RESERVED_RUN_NAME
from homog.generate.shards import (
    MANIFEST,
    open_unit,
    read_jsonl,
    remove_stale_tmp,
    shard_is_complete,
    shard_paths,
    write_shard,
)
from homog.models.registry import REASONING_FORMATS, AnswerRule, DatasetEntry, DatasetRegistry
from homog.tasks.prompts import Prompt
from homog.verify.code_extract import (
    LAST_COMPLETE_VERSION,
    NAME_TOLERANT_VERSION,
    entry_point_variant,
    rename_entry_point,
)
from homog.verify.config import GradingSettings
from homog.verify.records import VERIFIER_OF_TASK, Judgement, VerdictRecord, status_of
from homog.verify.truncation import (
    GRADING_POLICY,
    REASONING_CUTOFF,
    apply_policy,
    graded_record,
)

log = logging.getLogger("homog.verify")

VERDICTS_DIR = RESERVED_RUN_NAME
NO_EXTRA_STOPS = GradingSettings()


class Verifier(Protocol):
    name: str
    version: str

    def fingerprint(self) -> dict[str, Any]: ...

    def verify(
        self, records: Sequence[Mapping[str, Any]], prompts: Mapping[str, Prompt]
    ) -> list[Judgement]: ...


@dataclass(frozen=True)
class GenUnit:
    run: str
    model_dir: str  # <model>@<rev>[~<format>]
    task_dir: str  # <task>[-<split>]
    decoding: str
    path: Path

    @property
    def rel(self) -> Path:
        return Path(self.run, self.model_dir, self.task_dir, self.decoding)

    @property
    def label(self) -> str:
        return str(self.rel)


def discover_units(root: Path, run: str) -> list[GenUnit]:
    """Every generation unit of a run (a directory with a manifest), in sorted order."""
    run_dir = root / run
    return [
        GenUnit(run, m.parent.parent.parent.name, m.parent.parent.name, m.parent.name, m.parent)
        for m in sorted(run_dir.glob(f"*/*/*/{MANIFEST}"))
    ]


def task_split(task_dir: str, datasets: DatasetRegistry) -> tuple[str, str]:
    """`math500` -> (math500, its default split); `noveltybench-wildchat` -> (noveltybench,
    wildchat), matching how the generation engine names task directories."""
    task, _, split = task_dir.partition("-")
    entry = datasets.get(task)
    return task, (split or entry.split_file(None)[0])


def verdict_dir(root: Path, unit: GenUnit) -> Path:
    return root / VERDICTS_DIR / unit.rel


NAME_TOLERANT_SUFFIX = "_name_tolerant"  # verdicts/<run>_name_tolerant/... (D-080)


def name_tolerant_dir(root: Path, unit: GenUnit) -> Path:
    return (
        root / VERDICTS_DIR / f"{unit.run}{NAME_TOLERANT_SUFFIX}" / unit.rel.relative_to(unit.run)
    )


def _missing_entry_point(v: Mapping[str, Any]) -> bool:
    """Graded missing_entry_point, also when D-045 turned it into truncated_no_answer."""
    return v["outcome"] == "missing_entry_point" or (
        v["outcome"] == "truncated_no_answer"
        and (v.get("error") or "").startswith("missing_entry_point")
    )


@dataclass(frozen=True)
class VerifyOptions:
    limit: int | None = None  # first N prompts of each unit (pilots)
    recompute: bool = False  # delete a unit's verdicts made with other settings
    dry_run: bool = False

    def __post_init__(self) -> None:
        if self.limit is not None and self.limit <= 0:
            raise ValueError("limit must be positive")


@dataclass
class UnitResult:
    unit: str
    verifier: str
    n_shards: int = 0  # generation shards in scope
    n_new: int = 0  # verdict shards written now (or pending, in a dry run)
    n_verdicts: int = 0  # verdicts written now
    outcomes: Counter[str] = field(default_factory=Counter)
    wall_s: float = 0.0


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def unit_fingerprint(
    verifier: Verifier,
    entry: DatasetEntry,
    split: str,
    gen_manifest: Mapping[str, Any],
    extra_stops: Sequence[str] = (),
    answer_rule: AnswerRule | None = None,
) -> dict[str, Any]:
    grading: dict[str, Any] = {
        "policy": GRADING_POLICY,
        "base_fewshot_extra_stops": list(extra_stops),
    }
    if answer_rule is not None:  # only when set, so units graded by the format's rule keep theirs
        grading["answer_rule"] = answer_rule
        grading["answer_rule_version"] = LAST_COMPLETE_VERSION
    if gen_manifest["fingerprint"].get("prompt_format") in REASONING_FORMATS:  # D-078
        grading["reasoning_cutoff"] = REASONING_CUTOFF
    return {
        "verifier": verifier.fingerprint(),
        "grading": grading,
        "dataset": {"repo_id": entry.repo_id, "revision": entry.revision, "split": split},
        "generation_fingerprint_hash": gen_manifest["fingerprint_hash"],
    }


def verdict_row(
    record: Mapping[str, Any],
    row: int,
    shard: int,
    judgement: Judgement,
    verifier: Verifier,
    lenient: Judgement | None = None,
) -> dict[str, Any]:
    """`record` as graded (homog.verify.truncation.graded_record); `lenient`, for a sample cut
    off inside its reasoning, its grade on the last complete answer in the cut-off text."""
    j = judgement
    v = VerdictRecord(
        verifier=verifier.name,
        verifier_version=verifier.version,
        experiment=record["experiment"],
        model_id=record["model_id"],
        revision=record["revision"],
        resolved_sha=record["resolved_sha"],
        lineage=record["lineage"],
        stage=record["stage"],
        stage_kind=record["stage_kind"],
        rl_step=record["rl_step"],
        task=record["task"],
        split=record["split"],
        prompt_id=record["prompt_id"],
        prompt_format=record["prompt_format"],
        decoding=record["decoding"]["name"],
        sample_idx=record["sample_idx"],
        seed=record["seed"],
        generation_shard=shard,
        generation_row=row,
        finish_reason=record["finish_reason"],
        truncated=record["truncated"],
        stop_cut=record["stop_cut"],
        n_tokens=record["n_tokens"],
        max_tokens=record["decoding"]["max_tokens"],
        status=status_of(j.outcome),
        outcome=j.outcome,
        extraction_method=j.extraction_method,
        answer_rule=record.get("answer_rule"),
        cut_in_reasoning=bool(record.get("cut_in_reasoning")),
        lenient_status=None if lenient is None else status_of(lenient.outcome),
        lenient_outcome=None if lenient is None else lenient.outcome,
        n_code_blocks=j.n_code_blocks,
        extracted=j.extracted,
        expected=j.expected,
        match=j.match,
        error=j.error,
        failed_test_index=j.failed_test_index,
        reference_ok=j.reference_ok,
        timeout_s=j.timeout_s,
        memory_limit_enforced=j.memory_limit_enforced,
        cache_hit=j.cache_hit,
        exec_wall_s=j.exec_wall_s,
        platform=f"{platform.system()}-{platform.machine()}",
        created_at=_now(),
    )
    return v.model_dump(mode="json")


def _limited_ids(gen_manifest: Mapping[str, Any], limit: int | None) -> set[str] | None:
    if limit is None:
        return None
    ordered = [
        i for k in sorted(gen_manifest["shards"]) for i in gen_manifest["shards"][k]["prompt_ids"]
    ]
    return set(ordered[:limit])


def verify_unit(
    unit: GenUnit,
    root: Path,
    verifier: Verifier,
    entry: DatasetEntry,
    split: str,
    prompts: Mapping[str, Prompt],
    opts: VerifyOptions,
    grading: GradingSettings = NO_EXTRA_STOPS,
    answer_rule: AnswerRule | None = None,
) -> UnitResult:
    start = time.monotonic()
    gen_manifest = json.loads((unit.path / MANIFEST).read_text(encoding="utf-8"))
    out = verdict_dir(root, unit)
    if opts.recompute and not opts.dry_run and out.exists():
        log.info("%s: --recompute deletes %s", unit.label, out)
        shutil.rmtree(out)
    extra_stops = grading.extra_stops(entry.task)
    fp = unit_fingerprint(verifier, entry, split, gen_manifest, extra_stops, answer_rule)
    manifest = open_unit(out, fp, create=not opts.dry_run)
    if not opts.dry_run:
        remove_stale_tmp(out)
    result = UnitResult(unit.label, verifier.name)
    wanted = _limited_ids(gen_manifest, opts.limit)
    for key in sorted(gen_manifest["shards"]):
        entry_gen = gen_manifest["shards"][key]
        index = int(key)
        ids = [i for i in entry_gen["prompt_ids"] if wanted is None or i in wanted]
        if not ids:
            continue
        if not shard_is_complete(unit.path, gen_manifest, index, entry_gen["prompt_ids"]):
            log.warning(
                "%s: generation shard %s is listed but its file is not; skipped", unit.label, key
            )
            continue
        result.n_shards += 1
        source = {"generation_jsonl_sha256": entry_gen["jsonl"]["sha256"]}
        done = shard_is_complete(out, manifest, index, ids)
        if done and manifest["shards"][key].get("source") == source:
            continue
        result.n_new += 1
        if opts.dry_run:
            continue
        keep = set(ids)
        raw = [
            (row, r)
            for row, r in enumerate(read_jsonl(shard_paths(unit.path, index)[0]))
            if r["prompt_id"] in keep
        ]
        rows = [(row, graded_record(r, extra_stops, answer_rule)) for row, r in raw]
        judgements = verifier.verify([r for _, r in rows], prompts)
        # D-078's sensitivity: the samples cut off inside their reasoning, graded leniently
        cut = [i for i, (_, g) in enumerate(rows) if g["cut_in_reasoning"]]
        lenient_rows = [
            graded_record(raw[i][1], extra_stops, answer_rule, lenient=True) for i in cut
        ]
        lenient_of = dict(zip(cut, verifier.verify(lenient_rows, prompts), strict=True))
        verdicts = [
            verdict_row(
                r,
                row,
                index,
                apply_policy(j, r["truncated"]),
                verifier,
                None if i not in lenient_of else apply_policy(lenient_of[i], True),
            )
            for i, ((row, r), j) in enumerate(zip(rows, judgements, strict=True))
        ]
        write_shard(out, manifest, index, ids, verdicts, None, _now(), extra={"source": source})
        result.n_verdicts += len(verdicts)
        result.outcomes.update(v["outcome"] for v in verdicts)
    result.wall_s = time.monotonic() - start
    return result


PromptLoader = Callable[[DatasetEntry, str], list[Prompt]]


def name_tolerant_unit(
    unit: GenUnit,
    root: Path,
    verifier: Verifier,
    entry: DatasetEntry,
    split: str,
    prompts: Mapping[str, Prompt],
    opts: VerifyOptions,
    grading: GradingSettings = NO_EXTRA_STOPS,
    answer_rule: AnswerRule | None = None,
) -> UnitResult:
    """D-080's sensitivity for one code unit: every sample its verdicts grade as a missing entry
    point is graded again with a function named like the entry point up to case and underscores
    renamed to it. Writes only those samples, as full verdict rows plus `name_variant` and
    `primary_outcome`, to verdicts/<run>_name_tolerant/, one shard per verdict shard. The primary
    verdicts are not touched; verify them first."""
    start = time.monotonic()
    result = UnitResult(unit.label, verifier.name)
    primary_dir = verdict_dir(root, unit)
    if not (primary_dir / MANIFEST).exists():
        log.warning("%s: not verified yet; run python -m homog.verify first", unit.label)
        return result
    primary = json.loads((primary_dir / MANIFEST).read_text(encoding="utf-8"))
    out = name_tolerant_dir(root, unit)
    if opts.recompute and not opts.dry_run and out.exists():
        log.info("%s: --recompute deletes %s", unit.label, out)
        shutil.rmtree(out)
    fp = {
        "name_tolerant": NAME_TOLERANT_VERSION,
        "verdict_fingerprint_hash": primary["fingerprint_hash"],
    }
    manifest = open_unit(out, fp, create=not opts.dry_run)
    if not opts.dry_run:
        remove_stale_tmp(out)
    extra_stops = grading.extra_stops(entry.task)
    gen_manifest = json.loads((unit.path / MANIFEST).read_text(encoding="utf-8"))
    for key in sorted(primary["shards"]):
        index = int(key)
        ids = list(primary["shards"][key]["prompt_ids"])
        if not shard_is_complete(primary_dir, primary, index, ids):
            continue
        result.n_shards += 1
        source = {"verdict_jsonl_sha256": primary["shards"][key]["jsonl"]["sha256"]}
        if (
            shard_is_complete(out, manifest, index, ids)
            and manifest["shards"][key].get("source") == source
        ):
            continue
        result.n_new += 1
        if opts.dry_run:
            continue
        if not shard_is_complete(
            unit.path, gen_manifest, index, gen_manifest["shards"][key]["prompt_ids"]
        ):
            raise RuntimeError(f"{unit.label}: generation shard {key} is incomplete")
        gen = read_jsonl(shard_paths(unit.path, index)[0])
        picked = []
        for v in read_jsonl(shard_paths(primary_dir, index)[0]):
            if not _missing_entry_point(v):
                continue
            g = graded_record(gen[v["generation_row"]], extra_stops, answer_rule)
            ep = prompts[v["prompt_id"]].metadata["entry_point"]
            variant = entry_point_variant(g["text"], ep)
            if variant is not None:
                picked.append(
                    (v, {**g, "text": rename_entry_point(g["text"], variant, ep)}, variant)
                )
        judgements = verifier.verify([g for _, g, _ in picked], prompts)
        rows = [
            {
                **verdict_row(g, v["generation_row"], index, apply_policy(j, g["truncated"]),
                              verifier),
                "name_variant": variant,
                "primary_outcome": v["outcome"],
            }
            for (v, g, variant), j in zip(picked, judgements, strict=True)
        ]  # fmt: skip
        write_shard(out, manifest, index, ids, rows, None, _now(), extra={"source": source})
        result.n_verdicts += len(rows)
        result.outcomes.update(r["outcome"] for r in rows)
    result.wall_s = time.monotonic() - start
    return result


def verify_run(
    root: Path,
    run: str,
    datasets: DatasetRegistry,
    load_prompts: PromptLoader,
    make_verifier: Callable[[str], Verifier],
    opts: VerifyOptions,
    select: Callable[[GenUnit, str], bool] = lambda unit, task: True,
    grading: GradingSettings = NO_EXTRA_STOPS,
    rule_of: Callable[[GenUnit], AnswerRule | None] = lambda unit: None,
    name_tolerant: bool = False,
) -> list[UnitResult]:
    """Verify every selected unit of a run that has a verifier (NoveltyBench has none).
    `rule_of` gives a unit's grading rule (D-077; None: its prompt format's). `name_tolerant`
    runs D-080's sensitivity on the code units instead (homog.verify.stage.name_tolerant_unit)."""
    prompt_cache: dict[tuple[str, str], dict[str, Prompt]] = {}
    verifiers: dict[str, Verifier] = {}
    results = []
    try:
        for unit in discover_units(root, run):
            task, split = task_split(unit.task_dir, datasets)
            if not select(unit, task):
                continue
            kind = VERIFIER_OF_TASK.get(task)
            if kind is None:
                log.info("%s: no verifier for %s (open-ended; scored apart)", unit.label, task)
                continue
            if name_tolerant and kind != "code":
                continue
            entry = datasets.get(task)
            if (task, split) not in prompt_cache:
                prompt_cache[(task, split)] = {p.id: p for p in load_prompts(entry, split)}
            if kind not in verifiers:
                verifiers[kind] = make_verifier(kind)
            prompts = prompt_cache[(task, split)]
            run_unit = name_tolerant_unit if name_tolerant else verify_unit
            r = run_unit(unit, root, verifiers[kind], entry, split, prompts, opts, grading,
                         rule_of(unit))  # fmt: skip
            log.info(
                "%s: %d new of %d shards, %d verdicts %s (%.1fs)",
                unit.label, r.n_new, r.n_shards, r.n_verdicts, dict(r.outcomes), r.wall_s,
            )  # fmt: skip
            results.append(r)
    finally:
        for v in verifiers.values():
            close = getattr(v, "close", None)
            if close is not None:
                close()
    return results
