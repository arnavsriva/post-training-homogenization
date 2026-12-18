"""Reproduce the provisional strategy-clustering thresholds on the hand-written sets (D-050).

    python scripts/calibrate_strategy_thresholds.py [--domain code|math] [--device auto]

For each domain: distances of same- and different-strategy pairs, the agreement of the AST hash
(code) and of "same iff distance <= t" with the hand labels over a sweep of t, and the
configured threshold's line. For code it also compares the raw source with the normalized source
the metric embeds. Downloads the pinned embedders on first use.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from homog.analysis.annotation import agreement, auto_judgments, threshold_sweep
from homog.metrics.calibration import calibration_pairs, pair_distances
from homog.metrics.cli import resolve_device
from homog.metrics.code_strategy import normalized_source
from homog.metrics.config import load_metrics_settings
from homog.metrics.embed import HFEmbedder

REPO_ROOT = Path(__file__).resolve().parents[1]
SWEEP = [round(t, 2) for t in np.arange(0.0, 0.401, 0.01)]


def summary(name: str, distances: dict[str, float], gold: dict[str, bool], configured: float):
    same = np.array([d for p, d in distances.items() if gold[p]])
    diff = np.array([d for p, d in distances.items() if not gold[p]])
    sweep = threshold_sweep(distances, gold, SWEEP)
    best = max(a.accuracy or 0.0 for _, a in sweep)
    at_best = [t for t, a in sweep if a.accuracy == best]
    conf = agreement({p: d <= configured for p, d in distances.items()}, gold)
    merged = f"{conf.both_same}/{conf.both_same + conf.auto_diff_human_same}"
    apart = f"{conf.both_diff}/{conf.both_diff + conf.auto_same_human_diff}"
    print(f"  {name}: same-strategy distances {same.min():.3f}-{same.max():.3f} "
          f"(median {np.median(same):.3f}); different {diff.min():.3f}-{diff.max():.3f} "
          f"(median {np.median(diff):.3f})")  # fmt: skip
    print(f"    best accuracy {best:.2f} at t in [{min(at_best):.2f}, {max(at_best):.2f}]; "
          f"configured t={configured}: accuracy {conf.accuracy:.2f}, kappa {conf.kappa:.2f}, "
          f"same merged {merged}, different kept apart {apart}")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--domain", choices=["code", "math"], action="append")
    p.add_argument("--settings", type=Path, default=REPO_ROOT / "configs" / "metrics.yaml")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    settings = load_metrics_settings(args.settings)
    device = resolve_device(args.device)
    for domain in args.domain or ["code", "math"]:
        rows, gold = calibration_pairs(domain)
        print(f"{domain}: {len(rows)} pairs ({sum(gold.values())} same-strategy)")
        if domain == "code":
            embed = HFEmbedder(settings.embedders["code"], device).embed
            threshold = settings.strategy.code_cluster_threshold
            auto = auto_judgments(rows, embed, threshold)
            ast = agreement({k: bool(v.ast_same) for k, v in auto.items()}, gold)
            merged = f"{ast.both_same}/{ast.both_same + ast.auto_diff_human_same}"
            apart = f"{ast.both_diff}/{ast.both_diff + ast.auto_same_human_diff}"
            print(f"  AST hash: same merged {merged}, different kept apart {apart}")
            summary("raw source", pair_distances(rows, embed), gold, threshold)
            summary("normalized source (the metric's view)",
                    pair_distances(rows, embed, normalized_source), gold, threshold)  # fmt: skip
        else:
            embed = HFEmbedder(settings.embedders["text"], device).embed
            threshold = settings.strategy.math_cluster_threshold
            auto = auto_judgments(rows, embed, threshold)
            summary("answer removed (the metric's view)",
                    {k: v.distance for k, v in auto.items()}, gold, threshold)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
