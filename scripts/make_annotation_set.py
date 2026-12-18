"""Sample pairs of correct solutions for human validation of the strategy metrics (D-053).

    python scripts/make_annotation_set.py --config configs/experiments/X.yaml --out-dir DIR \
        [--n-pairs 150] [--domain code|math] [--annotators 2] [--seed 20261218] \
        [--decoding NAME ...] [--include-format-control] [--output-root PATH]

Reads generation and verdict shards under the output root; writes to DIR:
  - annotator_<i>.csv: pair_id, problem, sol_a, sol_b, same_strategy (blank), notes (blank);
    the stage is not shown;
  - key.csv: the hidden provenance of each pair (lineage, stage, checkpoint, decoder, samples);
    keep it from the annotators;
  - GUIDELINES.md for the annotators.
Score with scripts/score_annotations.py. Problem texts come from the pinned datasets (Hub
cache, or a download).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from homog.analysis.annotation import (
    DOMAIN_TASKS,
    GUIDELINES,
    collect_candidates,
    stratified_sample,
    write_annotation_set,
)
from homog.generate.config import load_experiment, resolve_output_root
from homog.metrics.config import load_metrics_settings
from homog.models.registry import load_dataset_registry
from homog.tasks.loading import load_task_prompts
from homog.verify.cli import _default_config_dir
from homog.verify.config import load_verify_settings
from homog.verify.stage import GenUnit


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-pairs", type=int, default=150)
    p.add_argument("--domain", choices=sorted(DOMAIN_TASKS), default="code")
    p.add_argument("--annotators", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--decoding", action="append", help="only these decoders (repeatable)")
    p.add_argument(
        "--include-format-control",
        action="store_true",
        help="also sample chat checkpoints run in base_fewshot (default: native formats only)",
    )
    p.add_argument("--output-root", default=None)
    p.add_argument("--config-dir", type=Path, default=None, help="default: the YAML's ../..")
    args = p.parse_args(argv)

    config = load_experiment(args.config)
    config_dir = args.config_dir or _default_config_dir(args.config)
    datasets = load_dataset_registry(config_dir / "datasets.yaml")
    settings = load_metrics_settings(config_dir / "metrics.yaml")
    grading = load_verify_settings(config_dir / "verify.yaml").grading
    root = resolve_output_root(args.output_root, config)

    def select(unit: GenUnit, task: str) -> bool:
        return (args.include_format_control or "~" not in unit.model_dir) and (
            not args.decoding or unit.decoding in args.decoding
        )

    candidates = collect_candidates(
        root,
        config.name,
        datasets,
        args.domain,
        settings.strategy.include_truncated,
        select,
        grading.extra_stops,
    )
    if not candidates:
        print("no pairs of distinct correct solutions found (verify first?)", file=sys.stderr)
        return 1
    pairs = stratified_sample(candidates, args.n_pairs, args.seed)
    problems: dict[tuple[str, str, str], str] = {}
    for task, split in sorted({(c.task, c.split) for c in pairs}):
        for prompt in load_task_prompts(datasets.get(task), split):
            problems[(task, split, prompt.id)] = prompt.text
    paths = write_annotation_set(pairs, problems, args.out_dir, args.seed, args.annotators)
    guide = args.out_dir / "GUIDELINES.md"
    guide.write_text(GUIDELINES[args.domain], encoding="utf-8")

    available = Counter(c.stratum for c in candidates)
    picked = Counter(c.stratum for c in pairs)
    print(f"{len(pairs)} pairs ({args.domain}) from {len(candidates)} candidates")
    for stratum in sorted(available):
        print(f"  {'/'.join(stratum)}: {picked[stratum]} of {available[stratum]}")
    if len(pairs) < args.n_pairs:
        print(f"warning: only {len(pairs)} pairs available, {args.n_pairs} asked", file=sys.stderr)
    for path in [*paths, guide]:
        print(f"wrote {path}")
    print("give annotator_<i>.csv and GUIDELINES.md to annotator i; keep key.csv hidden")
    return 0


if __name__ == "__main__":
    sys.exit(main())
