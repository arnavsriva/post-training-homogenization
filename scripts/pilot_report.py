"""Run report and compute projection (D-057, D-062).

    python scripts/pilot_report.py --config configs/experiments/main.yaml \
        [--project configs/experiments/rl_trajectory.yaml ...] [--budget 100] \
        [--baseline LINEAGE/STAGE] [--output-root DIR] [--out FILE]

For each checkpoint and task of the measured run (the pilot, then main.yaml's core run):
pass@1, pass@16, Vendi, distinct strategies among correct samples, mean token entropy, tokens/s and
compute units, with bootstrap CIs, and each checkpoint's paired difference from the baseline
(default: the experiment's first model that ran the decoder). Then the projected units of each
--project experiment on L4 and A100 against the budget, from the measured run's throughput and
lengths. The default targets are the queue's other experiments (D-062): rl_trajectory,
decoding_sweep and think; scripts/status.py projects the whole queue plan. Reads the run's
generations, verdicts, metric records and <output_root>/usage.jsonl; writes nothing unless
--out is given. The projection needs only generations; pass@k and diversity need the run's
verify and metrics jobs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from homog.analysis.diversity_summary import load_metric_records
from homog.analysis.pilot_report import model_key, render_pilot, sample_frame
from homog.analysis.projection import format_projection, measure, project
from homog.analysis.run_summary import load_records
from homog.analysis.verdict_summary import load_verdicts
from homog.generate.cli import default_config_dir
from homog.generate.config import METRICS_DIR, load_experiment, resolve_output_root
from homog.generate.plan import resolve_model
from homog.generate.runner import default_services, load_registries, select_tasks
from homog.generate.usage import USAGE_FILE, read_usage
from homog.jobs.plan import model_key as ref_key
from homog.metrics.config import load_metrics_settings
from homog.verify.stage import VERDICTS_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]
# The queue's experiments after main.yaml (D-062), projected from the measured run.
DEFAULT_TARGETS = tuple(
    REPO_ROOT / "configs" / "experiments" / f"{n}.yaml"
    for n in ("rl_trajectory", "decoding_sweep", "think")
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True, help="the measured experiment")
    p.add_argument(
        "--project",
        type=Path,
        action="append",
        default=None,
        help="experiment to project (repeatable; default: "
        + ", ".join(t.name for t in DEFAULT_TARGETS)
        + ")",
    )
    p.add_argument("--budget", type=float, default=100.0, help="compute units (Colab Pro: 100)")
    p.add_argument("--baseline", default=None, help="lineage/stage; default the first model")
    p.add_argument("--output-root", default=None)
    p.add_argument("--out", type=Path, default=None, help="also write the report here")
    args = p.parse_args(argv)

    config = load_experiment(args.config)
    regs = load_registries(default_config_dir(args.config))
    root = resolve_output_root(args.output_root, config)
    records = load_records(root / config.name)
    if not records:
        print(f"no generation shards under {root / config.name}", file=sys.stderr)
        return 1
    samples = sample_frame(records)
    vdir, mdir = root / VERDICTS_DIR / config.name, root / METRICS_DIR / config.name
    verdicts = load_verdicts(vdir) if vdir.exists() else []
    metric_records = load_metric_records(mdir) if mdir.exists() else []
    usage = read_usage(root / USAGE_FILE)
    settings = load_metrics_settings(default_config_dir(args.config) / "metrics.yaml")
    domains = {d.task: d.domain for d in regs.datasets.datasets}

    refs = list(config.models)
    if args.baseline:
        refs.sort(key=lambda r: ref_key(r) != args.baseline)
        if ref_key(refs[0]) != args.baseline:
            raise SystemExit(f"--baseline {args.baseline} is not a model of {config.name}")
    present = set(samples.model)
    order = []
    for ref in refs:
        spec = resolve_model(ref, regs.models)
        key = model_key({"model_id": spec.model_id, "revision": spec.revision})
        if key in present:
            order.append(key)
        else:
            print(f"note: {ref_key(ref)} has no samples yet; left out", file=sys.stderr)
    if not order:
        return 1

    parts = [render_pilot(config.name, samples, verdicts, metric_records, usage, order,
                          config.decoders, domains, settings, regs.compute)]  # fmt: skip
    measured = measure(usage, config.name, regs.compute) if regs.compute else None
    targets = args.project or [t for t in DEFAULT_TARGETS if t.exists()]
    for path in targets:
        if measured is None:
            parts.append("no configs/compute.yaml: no projection")
            break
        target = load_experiment(path)
        tregs = load_registries(default_config_dir(path))
        tasks = select_tasks(target, tregs, default_services(target))
        proj = project(target, tregs.models, tasks, domains, samples, measured, regs.compute)
        parts.append(format_projection(proj, args.budget, measured))
    text = "\n\n".join(parts)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
