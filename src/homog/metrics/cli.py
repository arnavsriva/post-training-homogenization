"""CLI: diversity metrics of an experiment's samples (D-046 to D-052).

    python -m homog.metrics --config configs/experiments/X.yaml \
        [--model NAME] [--task TASK] [--decoding NAME] [--limit N] [--device auto|cpu|cuda] \
        [--recompute] [--dry-run]

Reads `<output_root>/<run>/` and, for code and math, `<output_root>/verdicts/<run>/` (run
`python -m homog.verify` first); writes `<output_root>/metrics/<run>/` (same unit paths) and
caches embeddings in `<output_root>/embeddings/`. Then prints the metrics report (raw and
length-controlled, bootstrap CIs over prompts). Resumable and idempotent, like the other stages.
Runs on CPU (slow for long texts) or one GPU; models load in float32.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from homog.analysis.diversity_summary import load_metric_records, metrics_report, print_report
from homog.generate.config import METRICS_DIR, load_experiment, resolve_output_root
from homog.generate.usage import USAGE_FILE, UsageLog, detect_device, load_compute_rates
from homog.metrics.config import load_metrics_settings
from homog.metrics.embed import HFEmbedder
from homog.metrics.partition import NoveltyBenchClassifier
from homog.metrics.pos import SpacyTagger
from homog.metrics.stage import MetricsOptions, Resources, metrics_run
from homog.models.registry import load_dataset_registry
from homog.verify.cli import _check_filters, _default_config_dir, _model_dirs
from homog.verify.config import load_verify_settings
from homog.verify.stage import GenUnit, discover_units, task_split

log = logging.getLogger("homog.metrics")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m homog.metrics",
        description="Diversity metrics of an experiment's samples (resumable).",
    )
    p.add_argument("--config", "--experiment", dest="config", type=Path, required=True)
    p.add_argument("--model", action="append", help="model directory or lineage/stage")
    p.add_argument("--task", action="append", help="task (repeatable); default all")
    p.add_argument("--decoding", action="append", help="decoder name (repeatable)")
    p.add_argument("--limit", type=int, default=None, help="first N prompts of each unit")
    p.add_argument("--device", default="auto", help="auto (cuda if available), cpu or cuda")
    p.add_argument("--recompute", action="store_true", help="redo units made with other settings")
    p.add_argument("--dry-run", action="store_true", help="count pending shards only")
    p.add_argument("--no-report", action="store_true", help="skip the report at the end")
    p.add_argument(
        "--require-complete",
        action="store_true",
        help="exit 3 if shards still wait for verdicts (the job queue, D-055)",
    )
    p.add_argument("--output-root", default=None)
    p.add_argument("--config-dir", type=Path, default=None, help="default: the YAML's ../..")
    p.add_argument("--settings", type=Path, default=None, help="default: <config-dir>/metrics.yaml")
    return p


def resolve_device(value: str) -> str:
    if value != "auto":
        return value
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    config = load_experiment(args.config)
    config_dir = args.config_dir or _default_config_dir(args.config)
    datasets = load_dataset_registry(config_dir / "datasets.yaml")
    settings = load_metrics_settings(args.settings or config_dir / "metrics.yaml")
    grading = load_verify_settings(config_dir / "verify.yaml").grading
    root = resolve_output_root(args.output_root, config)
    opts = MetricsOptions(limit=args.limit, recompute=args.recompute, dry_run=args.dry_run)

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

    device = resolve_device(args.device)
    resources = Resources(
        root,
        settings,
        make_embedder=lambda kind: HFEmbedder(settings.embedders[kind], device),
        make_tagger=lambda: SpacyTagger(settings.lexical.spacy_model),
        make_scorer=lambda: NoveltyBenchClassifier(settings.partition, device),
    )
    start = time.monotonic()
    results = metrics_run(root, config.name, datasets, resources, opts, select, grading.extra_stops)
    wall = time.monotonic() - start
    for r in results:
        verb = "pending" if args.dry_run else "new"
        waiting = f", {r.n_waiting} waiting for verdicts" if r.n_waiting else ""
        print(f"{r.unit}: {r.n_new} {verb} of {r.n_shards} shards{waiting}, {r.n_prompts} prompts")
    if args.dry_run:
        return 0
    compute = config_dir / "compute.yaml"
    rates = load_compute_rates(compute) if compute.exists() and device != "cpu" else None
    UsageLog(root / USAGE_FILE, detect_device(), rates).log(
        "metrics",
        wall,
        run=config.name,
        units=len(results),
        new_shards=sum(r.n_new for r in results),
        prompts=sum(r.n_prompts for r in results),
        waiting_shards=sum(r.n_waiting for r in results),
        device=device,
    )
    if not args.no_report:
        records = load_metric_records(root / METRICS_DIR / config.name)
        if records:
            print_report(metrics_report(records, settings))
    waiting = sum(r.n_waiting for r in results)
    if args.require_complete and waiting:
        print(f"error: {waiting} shards still wait for verdicts; run verification first")
        return 3
    return 0
