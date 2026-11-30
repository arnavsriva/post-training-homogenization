"""Throughput, output-length and truncation summary of a generation run (Q-006, Q-009)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from homog.generate.shards import read_jsonl_gz


def load_records(experiment_dir: Path) -> list[dict[str, Any]]:
    """All records of an experiment; each gets a `_shard` key naming its shard file."""
    return [
        {**r, "_shard": str(f)}
        for f in sorted(experiment_dir.rglob("shard_*.jsonl.gz"))
        for r in read_jsonl_gz(f)
    ]


def summarize_records(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """One row per model x task x decoder: samples, lengths, truncation and throughput.

    Throughput is output tokens over backend wall time, summed per shard (each record carries
    its shard's timing), so it includes prefill and the tail of each shard.
    """
    rows = [
        {
            "model": f"{r['model_id']}@{r['revision'][:12]}",
            "task": f"{r['task']}-{r['split']}",
            "decoder": r["decoding"]["name"],
            "n_tokens": r["n_tokens"],
            "truncated": r["finish_reason"] == "length",
            "shard": r["_shard"],
            "shard_wall_s": r["timing"]["shard_wall_s"],
            "shard_output_tokens": r["timing"]["shard_output_tokens"],
        }
        for r in records
    ]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    keys = ["model", "task", "decoder"]
    per_sample = df.groupby(keys).agg(
        samples=("n_tokens", "size"),
        mean_tokens=("n_tokens", "mean"),
        p90_tokens=("n_tokens", lambda s: s.quantile(0.9)),
        max_tokens=("n_tokens", "max"),
        truncated_rate=("truncated", "mean"),
    )
    shards = df.drop_duplicates([*keys, "shard"]).groupby(keys)
    rate = shards["shard_output_tokens"].sum() / shards["shard_wall_s"].sum()
    return per_sample.assign(tokens_per_s=rate).reset_index()
