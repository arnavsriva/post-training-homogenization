#!/usr/bin/env python
"""Summarize a generation run: samples, output lengths, truncation rate and tokens/s.

Usage:
    python scripts/summarize_run.py --experiment-dir "$HOMOG_OUTPUT_ROOT/throughput_olmo_instruct" \
        --out-csv outputs/throughput_olmo_instruct.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from homog.analysis.run_summary import load_records, summarize_records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiment-dir", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    table = summarize_records(load_records(args.experiment_dir))
    if table.empty:
        print(f"no shards under {args.experiment_dir}")
        return 1
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out_csv, index=False)
        print(f"wrote {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
