"""CLI: sanity checks of one model's generations and verdicts (D-066).

    python -m homog.checks --config configs/experiments/X.yaml --model lineage/stage
        [--decoding NAME ...] [--output-root R] [--config-dir D]

Reads the model's complete generation shards and verdict shards (run verification first),
prints one row per task x decoder and every finding, and writes the report to
<output_root>/checks/<run>/<lineage>__<stage>[@decoders].json. Exit code 3 means a finding
reached its `stop` threshold: the job queue then holds the lineage's later generation jobs
(`python -m homog.jobs unstop LINEAGE` releases them). Thresholds and the model-card numbers
are in configs/checks.yaml.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from homog.checks.compute import build_cells, cell_record, judge, load_checks_config, worst
from homog.generate.cli import default_config_dir
from homog.generate.config import (
    CHECKS_DIR,
    ExperimentConfig,
    ModelRef,
    load_experiment,
    resolve_output_root,
)
from homog.generate.plan import ModelSpec, resolve_model
from homog.generate.runner import Registries, load_registries
from homog.generate.shards import completed_shard_files, read_jsonl, write_json_atomic
from homog.models.registry import AnswerRule
from homog.verify.config import load_verify_settings
from homog.verify.stage import VERDICTS_DIR
from homog.verify.truncation import graded_record

STOP_EXIT = 3  # the job runner reads this as "stop the lineage" (homog.jobs.runner)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m homog.checks", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--model", required=True, help="lineage/stage or lineage/checkpoint")
    p.add_argument("--decoding", action="append", help="decoder (repeatable); default: all")
    p.add_argument("--output-root", default=None)
    p.add_argument("--config-dir", type=Path, default=None, help="default: the YAML's ../..")
    return p


def find_model(config: ExperimentConfig, key: str) -> ModelRef:
    for ref in config.models:
        if f"{ref.lineage}/{ref.stage or ref.checkpoint}" == key:
            return ref
    raise SystemExit(f"--model {key} is not in {config.name}")


def unit_rels(
    config: ExperimentConfig, ref: ModelRef, regs: Registries, decoders: Sequence[str] | None
) -> list[Path]:
    """<model dir>/<task dir>/<decoder> of every unit of the model, relative to the run."""
    spec = resolve_model(ref, regs.models)
    tasks = set(config.tasks_for(ref))
    decs = [d for d in config.decoders_for(ref) if decoders is None or d in decoders]
    rels = []
    for fmt in spec.formats:
        for t in config.tasks:
            if t.task not in tasks:
                continue
            entry = regs.datasets.get(t.task)
            split, _ = entry.split_file(t.split)
            task_dir = t.task if entry.is_default_split(split) else f"{t.task}-{split}"
            rels += [Path(spec.slug_for(fmt), task_dir, d) for d in decs]
    return rels


def native_rule(spec: ModelSpec, model_dir: str) -> AnswerRule | None:
    """The model's grading rule (D-077) for a unit's model directory: its native format only,
    as in verification."""
    return spec.answer_rule if model_dir == spec.slug else None


def _records(unit_dir: Path) -> list[dict]:
    return [r for f in completed_shard_files(unit_dir) for r in read_jsonl(f)]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_experiment(args.config)
    config_dir = args.config_dir or default_config_dir(args.config)
    regs = load_registries(config_dir)
    checks = load_checks_config(config_dir / "checks.yaml")
    grading = load_verify_settings(config_dir / "verify.yaml").grading
    root = resolve_output_root(args.output_root, config)
    ref = find_model(config, args.model)
    spec = resolve_model(ref, regs.models)
    graded, verdicts = [], []
    for rel in unit_rels(config, ref, regs, args.decoding):
        rule = native_rule(spec, rel.parts[0])
        for r in _records(root / config.name / rel):
            graded.append(graded_record(r, grading.extra_stops(r["task"]), rule))
        verdicts += _records(root / VERDICTS_DIR / config.name / rel)
    if not graded:
        raise SystemExit(f"{args.model}: no complete generation shards in {root / config.name}")
    cells = build_cells(graded, verdicts, checks, seed=config.seed)
    findings = judge(cells, checks.thresholds)
    level = worst(findings)
    print(f"== Checks: {config.name} {args.model} ({len(graded):,} samples) ==")
    for c in cells:
        p1 = c.passk.get(1)
        ex = "-" if c.extraction_failed is None else f"{c.extraction_failed:.1%}"
        na = "" if c.no_answer is None else f" (in reasoning {c.no_answer:5.1%})"
        p1s = "-" if p1 is None else f"{p1[0]:.3f} [{p1[1]:.3f}, {p1[2]:.3f}]"
        refs = ", ".join(f"card pass@{r.k} {r.value:.3f} ({r.match})" for r in c.references)
        print(f"  {c.task:14s} {c.decoder:12s} {c.prompt_format:12s} prompts {c.n_prompts:4d}  "
              f"empty {c.empty:5.1%}  truncated {c.truncated:5.1%}{na}  "
              f"extraction failed {ex:>6s}  "
              f"pass@1 {p1s}  {refs or 'no card number'}")  # fmt: skip
    for f in findings:
        if f.level != "ok":
            print(f"  {f.level.upper()}: {f.task}/{f.decoder}: {f.message}")
    tag = "" if args.decoding is None else "@" + "+".join(args.decoding)
    out = root / CHECKS_DIR / config.name / f"{args.model.replace('/', '__')}{tag}.json"
    write_json_atomic(out, {"experiment": config.name, "model": args.model, "level": level,
                            "cells": [cell_record(c) for c in cells],
                            "findings": [asdict(f) for f in findings]})  # fmt: skip
    print(f"report: {out}")
    if level == "stop":
        lineage = ref.lineage
        for f in findings:
            if f.level == "stop":
                print(f"STOP: {lineage}: {f.task}/{f.decoder}: {f.message}")
        print(f"HELD: {lineage}: its later generation jobs are held. Check the inputs with "
              "scripts/preview_inputs.py; after a fix, `python -m homog.jobs unstop "
              f"{lineage}`.")  # fmt: skip
        return STOP_EXIT
    print(f"checks: {level}")
    return 0
