"""Print verdict counts and pass@k (bootstrap CIs) for a verified run.

    python scripts/summarize_verdicts.py --verdict-dir <output_root>/verdicts/<run> \
        [--ks 1 4 16] [--out-csv PREFIX] [--settings configs/verify.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from homog.analysis.verdict_summary import compact, load_verdicts, passk_table, verdict_counts
from homog.verify.config import load_verify_settings


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--verdict-dir", type=Path, required=True)
    p.add_argument("--ks", type=int, nargs="*", default=None, help="default: 1..max_k")
    p.add_argument("--settings", type=Path, default=Path("configs/verify.yaml"))
    p.add_argument("--out-csv", default=None, help="write PREFIX_counts.csv and PREFIX_passk.csv")
    args = p.parse_args()
    verdicts = load_verdicts(args.verdict_dir)
    counts = verdict_counts(verdicts)
    passk = passk_table(verdicts, load_verify_settings(args.settings).passk, args.ks)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(compact(counts).to_string(index=False))
        print()
        print(passk.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if args.out_csv:
        counts.to_csv(f"{args.out_csv}_counts.csv", index=False)
        passk.to_csv(f"{args.out_csv}_passk.csv", index=False)


if __name__ == "__main__":
    main()
