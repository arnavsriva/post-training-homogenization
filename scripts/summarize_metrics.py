"""Print diversity metrics per task x decoder: raw and length-controlled, with bootstrap CIs.

    python scripts/summarize_metrics.py --metrics-dir <output_root>/metrics/<run> \
        [--metric NAME ...] [--settings configs/metrics.yaml] [--out-csv PREFIX]

Reads the metric shards written by `python -m homog.metrics` (D-046 to D-052).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from homog.analysis.diversity_summary import load_metric_records, metrics_report, print_report
from homog.metrics.config import load_metrics_settings

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--metrics-dir", type=Path, required=True)
    p.add_argument("--metric", action="append", help="only these metrics (repeatable)")
    p.add_argument("--settings", type=Path, default=REPO_ROOT / "configs" / "metrics.yaml")
    p.add_argument("--out-csv", type=Path, default=None, help="write PREFIX_metrics.csv")
    args = p.parse_args(argv)
    records = load_metric_records(args.metrics_dir)
    if not records:
        print(f"no metric records under {args.metrics_dir}", file=sys.stderr)
        return 1
    report = metrics_report(records, load_metrics_settings(args.settings), args.metric)
    print_report(report)
    if args.out_csv is not None:
        path = args.out_csv.with_name(args.out_csv.name + "_metrics.csv")
        report.to_csv(path, index=False)
        print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
