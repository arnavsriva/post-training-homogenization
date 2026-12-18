"""Score the strategy annotations: inter-annotator agreement and each metric's agreement with
the human majority (D-053).

    python scripts/score_annotations.py --key DIR/key.csv \
        --annotations DIR/annotator_1.csv DIR/annotator_2.csv [DIR/annotator_3.csv] \
        [--settings configs/metrics.yaml] [--device auto] [--out-csv PATH]

Reports Cohen's kappa for each pair of annotators, the majority labels, and for each automatic
metric (code: identical normalized syntax trees, and embedding distance at the configured
clustering threshold; math: the embedding distance) accuracy, kappa and confusion counts against
the majority, a sweep over distance thresholds, and a breakdown by stage. The sweep's best
threshold is chosen on the same pairs it is scored on, so it is optimistic: report the
configured threshold's agreement, and the sweep only as a sensitivity check.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from homog.analysis.annotation import (
    Agreement,
    agreement,
    auto_judgments,
    cohen_kappa,
    majority,
    read_labels,
    read_rows,
    threshold_sweep,
)
from homog.metrics.cli import resolve_device
from homog.metrics.config import load_metrics_settings
from homog.metrics.embed import HFEmbedder

REPO_ROOT = Path(__file__).resolve().parents[1]
SWEEP = [round(t, 2) for t in np.arange(0.0, 0.401, 0.02)]


def fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def describe(name: str, a: Agreement) -> str:
    return (
        f"  {name:<22} n={a.n:<4} accuracy={fmt(a.accuracy)} kappa={fmt(a.kappa)} "
        f"[auto same: human same {a.both_same}, human diff {a.auto_same_human_diff}; "
        f"auto diff: human same {a.auto_diff_human_same}, human diff {a.both_diff}]"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--annotations", type=Path, nargs="+", required=True)
    p.add_argument("--settings", type=Path, default=REPO_ROOT / "configs" / "metrics.yaml")
    p.add_argument("--device", default="auto")
    p.add_argument("--out-csv", type=Path, default=None, help="per-pair judgments")
    args = p.parse_args(argv)
    if len(args.annotations) < 2:
        p.error("need at least two annotators")

    key = read_rows(args.key)
    domains = {r["domain"] for r in key}
    if len(domains) != 1:
        raise SystemExit(f"key mixes domains {sorted(domains)}")
    domain = domains.pop()
    labels = [read_labels(path) for path in args.annotations]
    ids = {r["pair_id"] for r in key}
    for path, lab in zip(args.annotations, labels, strict=True):
        if set(lab) != ids:
            raise SystemExit(f"{path}: pair ids differ from the key")

    print(f"{len(key)} pairs ({domain}), {len(labels)} annotators")
    for path, lab in zip(args.annotations, labels, strict=True):
        done = [v for v in lab.values() if v is not None]
        rate = sum(done) / len(done) if done else None
        print(f"  {path.name}: {len(done)} labeled, 'same' rate {fmt(rate)}")
    print("\nInter-annotator agreement (Cohen's kappa, pairs both labeled)")
    for (i, a), (j, b) in itertools.combinations(enumerate(labels, start=1), 2):
        both = [pid for pid in a if a[pid] is not None and b.get(pid) is not None]
        x, y = [bool(a[k]) for k in both], [bool(b[k]) for k in both]
        agree = sum(u == v for u, v in zip(x, y, strict=True)) / len(both) if both else None
        print(f"  {i} vs {j}: n={len(both)} raw agreement={fmt(agree)} "
              f"kappa={fmt(cohen_kappa(x, y))}")  # fmt: skip
    gold, no_majority = majority(labels)
    print(f"\nHuman majority: {len(gold)} pairs ({sum(gold.values())} same); "
          f"{no_majority} without a majority, left out")  # fmt: skip

    settings = load_metrics_settings(args.settings)
    kind = "code" if domain == "code" else "text"
    threshold = (
        settings.strategy.code_cluster_threshold
        if domain == "code"
        else settings.strategy.math_cluster_threshold
    )
    embedder = HFEmbedder(settings.embedders[kind], resolve_device(args.device))
    auto = auto_judgments(key, embedder.embed, threshold)

    print("\nAutomatic metrics vs the human majority (positive = 'same strategy')")
    if domain == "code":
        ast = {pid: bool(j.ast_same) for pid, j in auto.items()}
        print(describe("AST hash", agreement(ast, gold)))
    emb = {pid: j.embedding_same for pid, j in auto.items()}
    print(describe(f"embedding <= {threshold}", agreement(emb, gold)))

    print("\nEmbedding threshold sweep (in-sample; sensitivity only)")
    sweep = threshold_sweep({pid: j.distance for pid, j in auto.items()}, gold, SWEEP)
    for t, a in sweep:
        mark = " <- configured" if abs(t - threshold) < 1e-9 else ""
        print(f"  t={t:.2f} accuracy={fmt(a.accuracy)} kappa={fmt(a.kappa)}{mark}")

    print("\nBy stage (lineage/stage from the key)")
    strata: dict[str, list[str]] = defaultdict(list)
    for r in key:
        strata[f"{r['lineage']}/{r['stage']}"].append(r["pair_id"])
    for name, pids in sorted(strata.items()):
        g = {pid: gold[pid] for pid in pids if pid in gold}
        same = sum(g.values()) / len(g) if g else None
        parts = [f"  {name}: n={len(g)} human same={fmt(same)}"]
        if domain == "code":
            parts.append(f"AST acc={fmt(agreement(ast, g).accuracy)}")
        parts.append(f"embedding acc={fmt(agreement(emb, g).accuracy)}")
        print(" ".join(parts))

    if args.out_csv is not None:
        with args.out_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            names = [f"annotator_{i}" for i in range(1, len(labels) + 1)]
            w.writerow(["pair_id", "lineage", "stage", *names, "majority", "ast_same",
                        "distance", "embedding_same"])  # fmt: skip
            for r in key:
                pid, j = r["pair_id"], auto[r["pair_id"]]
                votes = [lab[pid] for lab in labels]
                w.writerow([pid, r["lineage"], r["stage"], *votes, gold.get(pid), j.ast_same,
                            f"{j.distance:.4f}", j.embedding_same])  # fmt: skip
        print(f"\nwrote {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
