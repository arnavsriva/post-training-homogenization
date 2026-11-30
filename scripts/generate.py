#!/usr/bin/env python
"""Sample k completions per prompt for every model, task and decoder in an experiment.

Resumable and idempotent: complete shards are skipped, so re-running a finished experiment is
a no-op. With the vLLM backend each model runs in its own subprocess, so the GPU is fully
freed between models (one model loaded at a time).

Usage:
    python scripts/generate.py --experiment configs/experiments/smoke_cpu.yaml \
        --output-root outputs/generations
    python scripts/generate.py --experiment ... --dry-run     # plan only, loads no model

The output root comes from --output-root, else $HOMOG_OUTPUT_ROOT, else the experiment YAML.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from homog.generate.config import load_experiment, resolve_output_root
from homog.generate.runner import (
    default_services,
    load_registries,
    plan_model,
    run_experiment,
    select_prompts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    p.add_argument("--output-root", default=None)
    p.add_argument("--model-index", type=int, default=None, help="run only this model entry")
    p.add_argument("--dry-run", action="store_true", help="list pending shards; load nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    for name in ("httpx", "httpx2"):  # one log line per Hub request otherwise
        logging.getLogger(name).setLevel(logging.WARNING)
    config = load_experiment(args.experiment)
    regs = load_registries(args.config_dir)
    root = resolve_output_root(args.output_root, config)
    services = default_services(config)

    if args.dry_run:
        prompts = select_prompts(config, regs, services)
        for i, ref in enumerate(config.models):
            plan = plan_model(config, ref, regs, services, root, prompts, dry_run=True)
            print(
                f"[{i}] {plan.spec.slug} sha={plan.resolved_sha[:12]} "
                f"pending {len(plan.pending)}/{plan.n_shards} shards"
            )
        return 0

    n_models = len(config.models)
    if config.backend == "vllm" and args.model_index is None and n_models > 1:
        for i in range(n_models):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--experiment",
                str(args.experiment),
                "--config-dir",
                str(args.config_dir),
                "--output-root",
                str(root),
                "--model-index",
                str(i),
            ]
            subprocess.run(cmd, check=True)
        return 0

    indices = None if args.model_index is None else [args.model_index]
    for r in run_experiment(config, regs, services, root, indices):
        rate = r.n_output_tokens / r.generate_wall_s if r.generate_wall_s else 0.0
        print(
            f"{r.slug}: {r.n_new_shards} new of {r.n_shards} shards, {r.n_samples} samples, "
            f"{r.n_output_tokens} tokens, load {r.model_load_s:.0f}s, "
            f"generate {r.generate_wall_s:.0f}s ({rate:.0f} tok/s)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
