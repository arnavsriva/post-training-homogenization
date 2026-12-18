#!/usr/bin/env python
"""Check every model and dataset repo in the registries on the Hugging Face Hub.

Reports existence, access (gated repos), commit SHA, parameter count, weight size,
license, chat-template presence, the intermediate RL checkpoint branches, and the
results of discovery searches. Also checks the embedders and classifier the diversity
metrics load (configs/metrics.yaml). Read-only; downloads no weights.

Usage:
    python scripts/verify_hub.py --out-md outputs/hub/verify_hub.md \
        --out-json outputs/hub/verify_hub.json

Exit code is 1 if any *required* repo is missing or inaccessible.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import huggingface_hub
from huggingface_hub import HfApi

from homog.metrics.config import load_metrics_settings, metric_repos
from homog.models.hub import (
    RepoReport,
    discover_datasets,
    discover_models,
    filter_step_branches,
    inspect_dataset,
    inspect_model,
    list_branches,
)
from homog.models.hub_report import (
    CheckpointSeriesReport,
    DiscoveryReport,
    HubReport,
    render_markdown,
)
from homog.models.registry import (
    DatasetRegistry,
    ModelRegistry,
    load_dataset_registry,
    load_model_registry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_report(
    api: HfApi,
    models: ModelRegistry,
    datasets: DatasetRegistry,
    checkpoint_detail: bool,
    extra_models: list[tuple[str, str, str]] | None = None,
) -> HubReport:
    model_reports = []
    for model_id, revision, required in models.unique_models():
        print(f"[model] {model_id}@{revision}", file=sys.stderr)
        r = inspect_model(api, model_id, revision, required)
        r.roles = models.roles(model_id)
        model_reports.append(r)
    for model_id, revision, role in extra_models or []:
        print(f"[metric model] {model_id}@{revision}", file=sys.stderr)
        r = inspect_model(api, model_id, revision, True)
        r.roles = [role]
        model_reports.append(r)

    series_reports = []
    for name, lineage in models.lineages.items():
        for spec in lineage.rl_checkpoints:
            print(f"[branches] {spec.model_id}", file=sys.stderr)
            branches = list_branches(api, spec.model_id)
            series = CheckpointSeriesReport(
                name, spec.model_id, spec.branch_pattern, sorted(branches), detailed=False
            )
            series.detailed = checkpoint_detail and spec.detail
            for branch in filter_step_branches(branches, spec.branch_pattern):
                if series.detailed:
                    print(f"[checkpoint] {spec.model_id}@{branch}", file=sys.stderr)
                    ckpt = inspect_model(api, spec.model_id, branch, lineage.required)
                else:
                    ckpt = RepoReport(spec.model_id, "model", branch, lineage.required)
                ckpt.roles = [f"{name}/rl_checkpoint"]
                series.checkpoints.append(ckpt)
            if series.detailed:
                main = inspect_model(api, spec.model_id, "main", lineage.required)
                fp = main.weights_fingerprint
                series.main_fingerprint = fp
                same = [c.revision for c in series.checkpoints if fp == c.weights_fingerprint]
                series.main_matches = same[0] if fp and same else None
            series_reports.append(series)

    dataset_reports = []
    for ds in datasets.datasets:
        print(f"[dataset] {ds.repo_id}@{ds.revision}", file=sys.stderr)
        r = inspect_dataset(api, ds.repo_id, ds.revision, ds.required)
        r.roles = [f"{ds.task} ({ds.domain})"]
        dataset_reports.append(r)

    discovery = []
    for d in models.discovery:
        print(f"[discover models] {d.author}/{d.search}", file=sys.stderr)
        hits = discover_models(api, d.search, d.author)
        discovery.append(DiscoveryReport("model", d.search, d.author, d.note, hits))
    for d in datasets.discovery:
        print(f"[discover datasets] {d.search}", file=sys.stderr)
        hits = discover_datasets(api, d.search, d.author)
        discovery.append(DiscoveryReport("dataset", d.search, d.author, d.note, hits))

    return HubReport(
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        hub_library_version=huggingface_hub.__version__,
        token_present=api.token is not None or huggingface_hub.get_token() is not None,
        models=model_reports,
        checkpoint_series=series_reports,
        datasets=dataset_reports,
        discovery=discovery,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", type=Path, default=REPO_ROOT / "configs" / "models.yaml")
    p.add_argument("--datasets", type=Path, default=REPO_ROOT / "configs" / "datasets.yaml")
    p.add_argument("--metrics", type=Path, default=REPO_ROOT / "configs" / "metrics.yaml")
    p.add_argument("--out-md", type=Path, default=None, help="also write Markdown here")
    p.add_argument("--out-json", type=Path, default=None, help="also write JSON here")
    p.add_argument(
        "--no-checkpoint-detail",
        action="store_true",
        help="list RL checkpoint branches without querying each one",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(
        HfApi(),
        load_model_registry(args.models),
        load_dataset_registry(args.datasets),
        checkpoint_detail=not args.no_checkpoint_detail,
        extra_models=metric_repos(load_metrics_settings(args.metrics)),
    )
    markdown = render_markdown(report)
    print(markdown)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(markdown, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report.to_json_dict(), indent=2), encoding="utf-8")
    return 1 if report.failures() else 0


if __name__ == "__main__":
    raise SystemExit(main())
