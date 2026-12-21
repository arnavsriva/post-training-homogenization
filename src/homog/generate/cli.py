"""CLI: sample k completions per prompt for the models, tasks and decoders of an experiment.

    python -m homog.generate --config configs/experiments/X.yaml \
        [--model SLUG] [--task TASK] [--decoding NAME] [--limit N] [--keep-cache] [--dry-run]

--model, --task and --decoding select a subset of the experiment (repeatable; default: all).
--model takes `<repo>@<rev>` as --dry-run prints it, or `lineage/stage`, or
`lineage/checkpoint`. --limit runs only the first N prompts of each task; a later full run
extends the same shards. Resumable and idempotent: complete shards are skipped, so re-running a
finished selection does nothing. With vLLM each model runs in its own subprocess, so the GPU is
fully freed between models. The output root comes from --output-root, else
$HOMOG_OUTPUT_ROOT, else the experiment YAML. Nothing here is Colab-specific, so the same
command runs on any machine with the pinned requirements (e.g. Modal).
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from homog.generate.config import (
    ExperimentConfig,
    ModelRef,
    load_experiment,
    resolve_output_root,
    reuse_sources,
)
from homog.generate.plan import resolve_model
from homog.generate.runner import (
    Registries,
    RunOptions,
    Services,
    default_services,
    load_registries,
    plan_model,
    run_experiment,
    select_tasks,
)

log = logging.getLogger("homog.generate")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m homog.generate",
        description="Sample k completions per prompt for an experiment (resumable).",
    )
    p.add_argument("--config", "--experiment", dest="config", type=Path, required=True)
    p.add_argument("--model", action="append", help="model to run (repeatable); default all")
    p.add_argument("--task", action="append", help="task to run (repeatable); default all")
    p.add_argument("--decoding", action="append", help="decoder name (repeatable); default all")
    p.add_argument("--limit", type=int, default=None, help="first N prompts per task only")
    p.add_argument("--output-root", default=None)
    p.add_argument("--config-dir", type=Path, default=None, help="default: the YAML's ../..")
    p.add_argument("--keep-cache", action="store_true", help="keep each model's HF cache")
    p.add_argument(
        "--reuse-only",
        action="store_true",
        help="copy reusable shards only; fail rather than load a model (D-063)",
    )
    p.add_argument("--dry-run", "--list", action="store_true", help="plan only; load nothing")
    p.add_argument("--model-index", type=int, default=None, help=argparse.SUPPRESS)
    return p


def default_config_dir(config_path: Path) -> Path:
    candidate = config_path.resolve().parent.parent
    return candidate if (candidate / "models.yaml").exists() else Path.cwd() / "configs"


def model_keys(ref: ModelRef, regs: Registries) -> set[str]:
    spec = resolve_model(ref, regs.models)
    return {spec.slug, f"{ref.lineage}/{ref.stage or ref.checkpoint}"}


def select_models(
    config: ExperimentConfig, regs: Registries, wanted: Sequence[str] | None
) -> list[int]:
    if not wanted:
        return list(range(len(config.models)))
    keys = [model_keys(ref, regs) for ref in config.models]
    unknown = [w for w in wanted if not any(w in k for k in keys)]
    if unknown:
        known = sorted(k for ks in keys for k in ks)
        raise SystemExit(f"unknown --model {unknown}; this experiment has {known}")
    return [i for i, k in enumerate(keys) if k & set(wanted)]


def _passthrough(args: argparse.Namespace, root: Path, config_dir: Path) -> list[str]:
    cmd = [
        "--config",
        str(args.config),
        "--config-dir",
        str(config_dir),
        "--output-root",
        str(root),
    ]
    for flag, values in (("--task", args.task), ("--decoding", args.decoding)):
        for v in values or ():
            cmd += [flag, v]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    if args.keep_cache:
        cmd.append("--keep-cache")
    if args.reuse_only:
        cmd.append("--reuse-only")
    return cmd


def main(
    argv: Sequence[str] | None = None,
    make_services: Callable[[ExperimentConfig], Services] = default_services,
) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    for name in ("httpx", "httpx2"):  # one log line per Hub request otherwise
        logging.getLogger(name).setLevel(logging.WARNING)
    config = load_experiment(args.config)
    config_dir = args.config_dir or default_config_dir(args.config)
    regs = load_registries(config_dir)
    root = resolve_output_root(args.output_root, config)
    opts = RunOptions(
        tasks=tuple(args.task) if args.task else None,
        decoders=tuple(args.decoding) if args.decoding else None,
        limit=args.limit,
        keep_cache=args.keep_cache or config.keep_hf_cache,
        reuse_runs=tuple(
            (d, src.name) for d, (_, src) in reuse_sources(config, args.config).items()
        ),
        reuse_only=args.reuse_only,
    )
    indices = (
        [args.model_index]
        if args.model_index is not None
        else select_models(config, regs, args.model)
    )
    services = make_services(config)

    if args.dry_run:
        tasks = select_tasks(config, regs, services, opts.tasks)
        for i in indices:
            plan = plan_model(
                config, config.models[i], regs, services, root, tasks, opts, dry_run=True
            )
            formats = ",".join(plan.spec.formats)
            print(
                f"[{i}] {plan.spec.slug} ({plan.spec.lineage}/{plan.spec.stage}, {formats}) "
                f"sha={plan.resolved_sha[:12]} pending {len(plan.pending)}/{plan.n_shards} shards"
            )
        return 0

    if config.backend == "vllm" and args.model_index is None and len(indices) > 1 \
            and not args.reuse_only:  # fmt: skip
        for i in indices:
            cmd = [sys.executable, "-m", "homog.generate", *_passthrough(args, root, config_dir)]
            subprocess.run([*cmd, "--model-index", str(i)], check=True)
        return 0

    for r in run_experiment(config, regs, services, root, indices, opts):
        rate = r.n_output_tokens / r.generate_wall_s if r.generate_wall_s else 0.0
        print(
            f"{r.slug}: {r.n_new_shards} new of {r.n_shards} shards, {r.n_samples} samples, "
            f"{r.n_output_tokens} tokens, load {r.model_load_s:.0f}s, "
            f"generate {r.generate_wall_s:.0f}s ({rate:.0f} tok/s), "
            f"freed {r.freed_bytes / 1e9:.1f} GB of HF cache"
        )
    return 0
