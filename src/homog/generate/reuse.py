"""Copy another run's samples instead of generating them again (D-063).

The RL trajectory and the decoding sweep sample a 150-prompt subset of the main experiment's
prompts. For decoders listed under the experiment's `reuse`, a shard is copied from the source
run when the source unit was made with the same model, revision, prompt format, decoder, k,
base seed, budget and entropy settings: then the copy holds exactly the samples this run would
draw (per-prompt seeds depend only on the base seed, task, prompt and decoder, D-035). Only the
prompt list, its size and the shard size may differ. A shard whose prompts are not all in the
source's complete shards is generated as usual.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from homog.generate.entropy import TokenStats
from homog.generate.shards import (
    MANIFEST,
    jsonl_bytes,
    read_jsonl,
    read_npz,
    shard_is_complete,
    shard_paths,
    token_arrays,
    write_bytes_atomic,
)

# Fingerprint keys that may differ between a source unit and a unit that reuses it.
MAY_DIFFER = frozenset({"prompt_ids_sha256", "n_prompts", "shard_size"})


def differing_keys(source: Mapping[str, Any], target: Mapping[str, Any]) -> list[str]:
    """Fingerprint keys (besides MAY_DIFFER) on which two units disagree."""
    keys = (set(source) | set(target)) - MAY_DIFFER
    return sorted(k for k in keys if source.get(k) != target.get(k))


@dataclass
class SourceUnit:
    """The complete shards of one source unit, indexed by prompt id."""

    unit_dir: Path
    experiment: str
    fingerprint_hash: str
    # prompt id -> (shard index, its k records in sample order)
    prompts: dict[str, tuple[int, list[dict[str, Any]]]] = field(default_factory=dict)
    _npz: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)

    def token_stats(self, shard: int, row: int | None) -> TokenStats | None:
        if row is None:
            return None
        if shard not in self._npz:
            path = shard_paths(self.unit_dir, shard)[1]
            self._npz[shard] = read_npz(path) if path.exists() else {}
        npz = self._npz[shard]
        if not npz:
            return None
        a = token_arrays(npz, row)
        exact = a.get("exact_entropy")
        return TokenStats(
            entropy=a["entropy"].astype(np.float64),
            tail_mass=a["tail_mass"].astype(np.float64),
            sampled_logprob=a["sampled_logprob"].astype(np.float64),
            exact_entropy=None if exact is None else exact.astype(np.float64),
        )


def open_source(unit_dir: Path, target_fingerprint: Mapping[str, Any]) -> SourceUnit | str:
    """The source unit, or why it cannot be used."""
    path = unit_dir / MANIFEST
    if not path.exists():
        return f"no source unit at {unit_dir}"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    target = json.loads(json.dumps(target_fingerprint))  # same JSON types as the manifest
    diff = differing_keys(manifest.get("fingerprint", {}), target)
    if diff:
        return f"source {unit_dir} differs in {diff}"
    src = SourceUnit(unit_dir, "", manifest["fingerprint_hash"])
    for key, entry in sorted(manifest["shards"].items()):
        index = int(key)
        ids = list(entry["prompt_ids"])
        if not shard_is_complete(unit_dir, manifest, index, ids):
            continue
        by_prompt: dict[str, list[dict[str, Any]]] = {}
        for rec in read_jsonl(shard_paths(unit_dir, index)[0]):
            src.experiment = rec["experiment"]
            by_prompt.setdefault(rec["prompt_id"], []).append(rec)
        for pid, recs in by_prompt.items():
            src.prompts[pid] = (index, sorted(recs, key=lambda r: r["sample_idx"]))
    return src


@dataclass(frozen=True)
class CopiedShard:
    records: list[dict[str, Any]]
    stats: list[TokenStats] | None
    output_tokens: int


def copy_shard(
    src: SourceUnit,
    prompt_ids: Sequence[str],
    k: int,
    experiment: str,
    run_fingerprint: str,
) -> CopiedShard | None:
    """The shard's records taken from the source, renumbered for this run; None if any prompt
    lacks its k samples there."""
    picked = []
    for pid in prompt_ids:
        entry = src.prompts.get(pid)
        if entry is None or [r["sample_idx"] for r in entry[1]] != list(range(k)):
            return None
        picked.append(entry)
    records: list[dict[str, Any]] = []
    stats: list[TokenStats] = []
    n_with_stats = 0
    for shard, recs in picked:
        for rec in recs:
            ts = src.token_stats(shard, rec.get("token_stats_row"))
            row = None
            if ts is not None:
                row = len(stats)
                stats.append(ts)
                n_with_stats += 1
            records.append(
                {
                    **rec,
                    "experiment": experiment,
                    "run_fingerprint": run_fingerprint,
                    "token_stats_row": row,
                    "reused_from": {
                        "experiment": rec["experiment"],
                        "run_fingerprint": rec["run_fingerprint"],
                        "shard": shard,
                        "token_stats_row": rec.get("token_stats_row"),
                    },
                }
            )
    if n_with_stats and n_with_stats != len(records):
        return None  # mixed: some source rows lost their arrays; generate instead
    return CopiedShard(records, stats or None, sum(r["n_tokens"] for r in records))


def copy_inputs(source_task_dir: Path, target_path: Path, prompt_ids: Sequence[str]) -> bool:
    """Write the target's inputs.jsonl from the source's rows (same model and format)."""
    src = source_task_dir / "inputs.jsonl"
    if target_path.exists() or not src.exists():
        return target_path.exists()
    rows = {r["prompt_id"]: r for r in read_jsonl(src)}
    if not set(prompt_ids) <= set(rows):
        return False
    write_bytes_atomic(target_path, jsonl_bytes(rows[p] for p in prompt_ids))
    return True
