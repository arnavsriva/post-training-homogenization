"""CLI: verify the generated samples of an experiment (CPU only; D-043).

    python -m homog.verify --config configs/experiments/X.yaml \
        [--model NAME] [--task TASK] [--decoding NAME] [--limit N] [--workers N] \
        [--recompute] [--dry-run]

Reads `<output_root>/<run>/`, writes `<output_root>/verdicts/<run>/` (same unit paths), then
prints verdict counts for the whole run. --model takes a model directory as written by the
generation engine (`<repo>@<rev>`, optionally with `~base_fewshot`) or `lineage/stage`.
A checkpoint whose models.yaml entry sets `answer_rule` (D-077) is graded by it in its native
format; --answer-rule overrides that for every selected unit (`format`: the prompt format's
own rule; a rule name: that rule). The rule is part of a verdict unit's fingerprint, so an
override needs its own --output-root or --recompute.
Resumable and idempotent, like generation. Needs no GPU, torch or vLLM, so it runs on a Colab
CPU runtime as well as locally; it can run while generation is still writing (only complete
shards are read).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from homog.analysis.verdict_summary import compact, load_verdicts, verdict_counts
from homog.generate.config import load_experiment, load_prompt_registry, resolve_output_root
from homog.generate.plan import resolve_model
from homog.generate.prompting import query_text
from homog.generate.usage import UsageLog, detect_device, usage_path
from homog.models.registry import (
    ANSWER_RULES,
    AnswerRule,
    DatasetEntry,
    load_dataset_registry,
    load_model_registry,
)
from homog.tasks.prompts import Prompt
from homog.verify.code_verifier import CodeVerifier
from homog.verify.config import load_verify_settings
from homog.verify.math_verifier import MathVerifier
from homog.verify.stage import (
    VERDICTS_DIR,
    GenUnit,
    Verifier,
    VerifyOptions,
    discover_units,
    task_split,
    verify_run,
)

log = logging.getLogger("homog.verify")
PromptLoader = Callable[[DatasetEntry, str], list[Prompt]]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m homog.verify",
        description="Verify an experiment's code and math samples (resumable, CPU only).",
    )
    p.add_argument("--config", "--experiment", dest="config", type=Path, required=True)
    p.add_argument("--model", action="append", help="model directory or lineage/stage")
    p.add_argument("--task", action="append", help="task (repeatable); default all")
    p.add_argument("--decoding", action="append", help="decoder name (repeatable)")
    p.add_argument("--limit", type=int, default=None, help="first N prompts of each unit")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="parallel checks")
    p.add_argument("--recompute", action="store_true", help="redo units made with other settings")
    p.add_argument("--dry-run", action="store_true", help="count pending shards only")
    p.add_argument("--output-root", default=None)
    p.add_argument("--config-dir", type=Path, default=None, help="default: the YAML's ../..")
    p.add_argument("--settings", type=Path, default=None, help="default: <config-dir>/verify.yaml")
    p.add_argument("--answer-rule", choices=("model", "format", *ANSWER_RULES), default="model",
                   help="grading rule: the model's (models.yaml; default), the prompt format's, "
                   "or this one for every selected unit (D-077)")  # fmt: skip
    p.add_argument(
        "--name-tolerant",
        action="store_true",
        help="only D-080's sensitivity (by default it follows the primary pass): regrade missing "
        "entry points named like the entry point up to case and underscores, into "
        "verdicts/<run>_name_tolerant/",
    )
    p.add_argument("--skip-name-tolerant", action="store_true",
                   help="the primary verdicts only, without D-080's sensitivity")  # fmt: skip
    return p


def answer_rules(config_path: Path, config_dir: Path) -> dict[str, AnswerRule]:
    """Model directory -> its models.yaml grading rule, native format only (D-077)."""
    config = load_experiment(config_path)
    models = load_model_registry(config_dir / "models.yaml")
    out: dict[str, AnswerRule] = {}
    for ref in config.models:
        spec = resolve_model(ref, models)
        if spec.answer_rule is not None:
            out[spec.slug] = spec.answer_rule
    return out


def _default_config_dir(config_path: Path) -> Path:
    candidate = config_path.resolve().parent.parent
    return candidate if (candidate / "datasets.yaml").exists() else Path.cwd() / "configs"


def _model_dirs(wanted: Sequence[str], config_path: Path, config_dir: Path) -> set[str]:
    """--model values as model directory names (lineage/stage resolved via the experiment)."""
    config = load_experiment(config_path)
    models = load_model_registry(config_dir / "models.yaml")
    out = set()
    for w in wanted:
        if "@" in w:
            out.add(w)
            continue
        for ref in config.models:
            if w == f"{ref.lineage}/{ref.stage or ref.checkpoint}":
                out.add(resolve_model(ref, models).slug)
    return out


def _check_filters(units: Sequence[GenUnit], tasks: dict[GenUnit, str], args: argparse.Namespace,
                   model_dirs: set[str] | None) -> None:  # fmt: skip
    known = {
        "--model": {u.model_dir for u in units} | {u.model_dir.split("~")[0] for u in units},
        "--task": set(tasks.values()),
        "--decoding": {u.decoding for u in units},
    }
    asked = {
        "--model": model_dirs if args.model else None,
        "--task": set(args.task or []) or None,
        "--decoding": set(args.decoding or []) or None,
    }
    for flag, values in asked.items():
        if values is not None and not values & known[flag]:
            raise SystemExit(
                f"{flag} {sorted(values)} matches nothing; this run has {sorted(known[flag])}"
            )


def main(argv: Sequence[str] | None = None, load_prompts: PromptLoader | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    config = load_experiment(args.config)
    config_dir = args.config_dir or _default_config_dir(args.config)
    datasets = load_dataset_registry(config_dir / "datasets.yaml")
    prompt_formats = load_prompt_registry(config_dir / "prompts.yaml")
    settings = load_verify_settings(args.settings or config_dir / "verify.yaml")
    root = resolve_output_root(args.output_root, config)
    opts = VerifyOptions(limit=args.limit, recompute=args.recompute, dry_run=args.dry_run)
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if load_prompts is None:
        from homog.tasks.loading import load_task_prompts

        def load_prompts(entry: DatasetEntry, split: str) -> list[Prompt]:
            return load_task_prompts(entry, split)

    units = discover_units(root, config.name)
    if not units:
        raise SystemExit(f"no generation units under {root / config.name}")
    tasks = {u: task_split(u.task_dir, datasets)[0] for u in units}
    model_dirs = _model_dirs(args.model, args.config, config_dir) if args.model else None
    _check_filters(units, tasks, args, model_dirs)

    def select(unit: GenUnit, task: str) -> bool:
        return (
            (model_dirs is None or unit.model_dir in model_dirs
             or unit.model_dir.split("~")[0] in model_dirs)
            and (not args.task or task in args.task)
            and (not args.decoding or unit.decoding in args.decoding)
        )  # fmt: skip

    def query(prompt: Prompt) -> str:
        return query_text(prompt, prompt_formats.get(prompt.task).base_fewshot)

    def make_verifier(kind: str) -> Verifier:
        if kind == "code":
            return CodeVerifier(settings.code, query, args.workers)
        # one worker: check in this process's main thread (math-verify's timeouts need it)
        return MathVerifier(settings.math, args.workers if args.workers > 1 else 0)

    rules = answer_rules(args.config, config_dir)

    def rule_of(unit: GenUnit) -> AnswerRule | None:
        if args.answer_rule == "format":
            return None
        if args.answer_rule != "model":
            return args.answer_rule  # type: ignore[return-value]
        return rules.get(unit.model_dir)

    if args.name_tolerant and args.skip_name_tolerant:
        raise SystemExit("--name-tolerant and --skip-name-tolerant exclude each other")
    passes = [args.name_tolerant]  # True: D-080's sensitivity
    if not args.name_tolerant and not args.skip_name_tolerant and not args.dry_run:
        passes.append(True)  # it follows the primary pass (code units only)
    for tolerant in passes:
        start = time.monotonic()
        results = verify_run(
            root, config.name, datasets, load_prompts, make_verifier, opts, select,
            settings.grading, rule_of, tolerant,
        )  # fmt: skip
        wall = time.monotonic() - start
        label = " (D-080 name-tolerant)" if tolerant else ""
        for r in results:
            verb = "pending" if args.dry_run else "new"
            print(f"{r.unit}{label}: {r.n_new} {verb} of {r.n_shards} shards, "
                  f"{r.n_verdicts} verdicts")  # fmt: skip
        if args.dry_run:
            return 0
        outcomes: Counter[str] = Counter()
        for r in results:
            outcomes.update(r.outcomes)
        UsageLog(usage_path(root), detect_device(), None).log(
            "verify_name_tolerant" if tolerant else "verify",
            wall,
            run=config.name,
            units=len(results),
            new_shards=sum(r.n_new for r in results),
            verdicts=sum(r.n_verdicts for r in results),
            outcomes=dict(outcomes),
            workers=args.workers,
        )
    if args.name_tolerant:
        return 0
    table = verdict_counts(load_verdicts(root / VERDICTS_DIR / config.name))
    if not table.empty:
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(compact(table).to_string(index=False))
    return 0
