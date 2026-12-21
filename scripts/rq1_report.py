"""RQ1 stage attribution: diversity per stage and the change at each transition, per domain
(D-071; homog.analysis.rq1).

    python scripts/rq1_report.py --config configs/experiments/main.yaml \
        [--config configs/experiments/think.yaml] [--output-root DIR] [--decoder native] \
        [--lineage olmo3_7b_instruct --lineage tulu3_8b] [--metric NAME ...] \
        [--figure-metric vendi --figure-metric full_distinct_2] [--out-dir DIR]

Reads the metric records of every run given (python -m homog.metrics first) and the chains in
configs/models.yaml. Writes rq1_levels.csv, rq1_transitions.csv and one figure per
--figure-metric (rq1_<metric>.pdf and .png) to --out-dir (default
<output_root>/analysis/rq1/<decoder>).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from homog.analysis.diversity_summary import load_metric_records
from homog.analysis.rq1 import attribution, chain_stages, print_attribution
from homog.analysis.rq1_figure import plot_attribution
from homog.generate.cli import default_config_dir
from homog.generate.config import (
    ANALYSIS_DIR,
    METRICS_DIR,
    load_experiment,
    resolve_output_root,
)
from homog.generate.runner import load_registries
from homog.metrics.config import load_metrics_settings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, action="append", required=True,
                   help="experiment YAML whose run's metrics to read (repeatable)")  # fmt: skip
    p.add_argument("--config-dir", type=Path, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--decoder", default="native")
    p.add_argument("--lineage", action="append", help="default: every lineage with a chain")
    p.add_argument("--metric", action="append", help="only these metrics (repeatable)")
    p.add_argument("--figure-metric", action="append",
                   help="draw the figure for this metric (repeatable; default vendi)")  # fmt: skip
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args(argv)
    configs = [load_experiment(c) for c in args.config]
    config_dir = args.config_dir or default_config_dir(args.config[0])
    regs = load_registries(config_dir)
    settings = load_metrics_settings(config_dir / "metrics.yaml")
    root = resolve_output_root(args.output_root, configs[0])
    lineages = args.lineage or [n for n, lin in regs.models.lineages.items()
                                if lin.chain and lin.required]  # fmt: skip
    chains = [chain_stages(regs.models, n) for n in lineages]
    domains = {d.task: d.domain for d in regs.datasets.datasets}
    records = []
    for c in configs:
        records += load_metric_records(root / METRICS_DIR / c.name)
    if not records:
        print(f"no metric records under {root / METRICS_DIR} for "
              f"{[c.name for c in configs]}", file=sys.stderr)  # fmt: skip
        return 1
    levels, transitions = attribution(records, chains, domains, settings, args.decoder,
                                      args.metric)  # fmt: skip
    print_attribution(levels, transitions)
    if levels.empty:
        return 1
    out = args.out_dir or root / ANALYSIS_DIR / "rq1" / args.decoder
    out.mkdir(parents=True, exist_ok=True)
    levels.to_csv(out / "rq1_levels.csv", index=False)
    transitions.to_csv(out / "rq1_transitions.csv", index=False)
    print(f"\nwrote {out / 'rq1_levels.csv'} and {out / 'rq1_transitions.csv'}")
    for metric in args.figure_metric or ["vendi"]:
        if metric not in set(levels.metric):
            print(f"{metric}: no RQ1 rows; no figure")
            continue
        for ext in ("pdf", "png"):
            path = plot_attribution(levels, transitions, metric, out / f"rq1_{metric}.{ext}")
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
