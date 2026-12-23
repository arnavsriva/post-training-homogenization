"""Print verdict counts and pass@k (bootstrap CIs) for a verified run.

    python scripts/summarize_verdicts.py --verdict-dir <output_root>/verdicts/<run> \
        [--rerun-dir <output_root>/verdicts/<run>_rerun] [--ks 1 4 16] [--out-csv PREFIX] \
        [--settings configs/verify.yaml] [--reasoning-cutoff] \
        [--name-tolerant <output_root>/verdicts/<run>_name_tolerant]

With --reasoning-cutoff (D-078), it also prints, per cell, the samples cut off inside their
reasoning and pass@k under the lenient sensitivity, with the paired difference (the appendix).
With --name-tolerant (D-080), it prints the samples graded as a missing entry point, those whose
function was only renamed (case, underscores) and regraded by `python -m homog.verify
--name-tolerant`, and pass@k with exact names and name-tolerant, with the paired difference.
With --rerun-dir (D-045), the truncated prompts of cells above the flag rate also take their
samples from the rerun, and pass@k is printed both ways with a `differs` column.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from homog.analysis.name_tolerance import tolerant_counts, tolerant_difference
from homog.analysis.reasoning_cutoff import FOOTNOTE_SHARE, affected_counts, lenient_difference
from homog.analysis.truncation import passk_comparison, with_reruns
from homog.analysis.verdict_summary import compact, load_verdicts, passk_table, verdict_counts
from homog.verify.config import load_verify_settings


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--verdict-dir", type=Path, required=True)
    p.add_argument("--rerun-dir", type=Path, default=None, help="verdicts of <run>_rerun")
    p.add_argument("--ks", type=int, nargs="*", default=None, help="default: 1..max_k")
    p.add_argument("--settings", type=Path, default=Path("configs/verify.yaml"))
    p.add_argument("--out-csv", default=None, help="write PREFIX_counts.csv and PREFIX_passk.csv")
    p.add_argument("--reasoning-cutoff", action="store_true", help="D-078's counts and lenient")
    p.add_argument("--name-tolerant", type=Path, default=None,
                   help="verdicts of <run>_name_tolerant (D-080)")  # fmt: skip
    args = p.parse_args()
    settings = load_verify_settings(args.settings)
    verdicts = load_verdicts(args.verdict_dir)
    counts = verdict_counts(verdicts)
    passk = passk_table(verdicts, settings.passk, args.ks)
    fmt = {"float_format": lambda x: f"{x:.3f}", "index": False}
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(compact(counts).to_string(index=False))
        print()
        print(passk.to_string(**fmt))
        if args.reasoning_cutoff:
            affected = affected_counts(verdicts)
            diff = lenient_difference(verdicts, settings.passk, args.ks)
            print("\nD-078: samples cut off inside their reasoning (fail; lenient grades them):")
            print(affected.to_string(**fmt))
            top = affected["changed_share"].max() if len(affected) else 0.0
            where = "a footnote" if top < FOOTNOTE_SHARE else "the main text, with the appendix"
            print(f"\nlargest share of samples changed: {top:.1%} -> {where}")
            print("\npass@k under D-078 and lenient, paired difference (lenient - primary):")
            print(diff.to_string(**fmt))
            if args.out_csv:
                affected.to_csv(f"{args.out_csv}_reasoning_cutoff.csv", index=False)
                diff.to_csv(f"{args.out_csv}_passk_lenient.csv", index=False)
        if args.name_tolerant is not None:
            tolerant = load_verdicts(args.name_tolerant)
            renamed = tolerant_counts(verdicts, tolerant)
            renamed = renamed[renamed["missing_entry_point"] > 0]
            diff = tolerant_difference(verdicts, tolerant, settings.passk, args.ks)
            print("\nD-080: missing entry points, and those only renamed (case, underscores):")
            print(renamed.to_string(**fmt))
            print("\npass@k with exact names and name-tolerant (difference: tolerant - exact):")
            print(diff[diff["difference"] != 0].to_string(**fmt))
            if args.out_csv:
                renamed.to_csv(f"{args.out_csv}_name_tolerant.csv", index=False)
                diff.to_csv(f"{args.out_csv}_passk_name_tolerant.csv", index=False)
        if args.rerun_dir is not None:
            merged, subs = with_reruns(
                verdicts, load_verdicts(args.rerun_dir), settings.truncation.flag_rate
            )
            print(f"\nWith reruns of truncated prompts (cells above "
                  f"{settings.truncation.flag_rate:.0%} truncation):")  # fmt: skip
            for s in subs:
                print(
                    f"  {' / '.join(s.cell)}: {s.replaced} of {s.truncated_prompts} truncated "
                    f"prompts replaced; {s.still_truncated} rerun samples still truncated"
                )
            replaced = [s.cell for s in subs if s.replaced]
            shown = passk_comparison(verdicts, merged, settings.passk, args.ks, replaced)
            print(shown.to_string(**fmt))
            n = int(shown["differs"].sum())
            print(
                f"\n{n} of {len(shown)} rows differ beyond the CIs"
                + (": report both." if n else ".")
            )
            if args.out_csv:
                shown.to_csv(f"{args.out_csv}_passk_rerun.csv", index=False)
    if args.out_csv:
        counts.to_csv(f"{args.out_csv}_counts.csv", index=False)
        passk.to_csv(f"{args.out_csv}_passk.csv", index=False)


if __name__ == "__main__":
    main()
