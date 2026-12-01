"""Resumable, idempotent shard storage (D-011, D-039).

Layout under <output_root>/<run_name>/ (run_name = the experiment's `name`):

    <model>@<rev>[~<format>]/<task>/inputs.jsonl                  exact model inputs
    <model>@<rev>[~<format>]/<task>/<decoder>/manifest.json         fingerprint + done shards
    <model>@<rev>[~<format>]/<task>/<decoder>/shard_0000.jsonl      one record per sample
    <model>@<rev>[~<format>]/<task>/<decoder>/shard_0000.npz        per-token arrays

<model> is the repo id with "/" -> "__"; <rev> is the first 12 characters of a commit SHA or a
branch name; "~<format>" marks a run in a format other than the checkpoint's own (the
base-format control, D-036); <task> gets "-<split>" for a non-default split.

Each shard is written as: .npz, then .jsonl, then the manifest entry; every file goes to a
temporary name first and is renamed. A shard is complete only when the manifest lists it with
the planned prompt ids and its files have the recorded sizes; anything else is regenerated
(seeds are deterministic) and overwritten. A restart therefore never duplicates samples.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from homog.generate.entropy import TokenStats

MANIFEST = "manifest.json"
MANIFEST_VERSION = 2
_SHA = re.compile(r"^[0-9a-f]{40}$")


class FingerprintMismatchError(RuntimeError):
    """An existing unit was produced with different settings; refuse to mix them."""


def model_slug(model_id: str, revision: str) -> str:
    label = revision[:12] if _SHA.match(revision) else revision
    return f"{model_id.replace('/', '__')}@{label}"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint_hash(fingerprint: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(fingerprint).encode()).hexdigest()[:16]


# --- atomic files -----------------------------------------------------------------------------


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def remove_stale_tmp(directory: Path) -> int:
    """Delete temp files a killed process left behind (single writer per unit assumed)."""
    if not directory.is_dir():
        return 0
    stale = [p for p in directory.iterdir() if p.name.startswith(".") and ".tmp-" in p.name]
    for p in stale:
        p.unlink(missing_ok=True)
    return len(stale)


def write_json_atomic(path: Path, obj: Any) -> None:
    write_bytes_atomic(path, (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode())


def jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# --- per-token arrays -------------------------------------------------------------------------


def npz_bytes(stats: Sequence[TokenStats]) -> bytes:
    """Per-token arrays of a shard, concatenated over samples in record order.

    Record r owns positions offsets[r]:offsets[r + 1]. Entropies and tail mass are float16,
    sampled log-probs float32. `exact_entropy` is present only if every sample has it.
    """
    offsets = np.zeros(len(stats) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([s.n_positions for s in stats])

    def cat(arrays: list[np.ndarray], dtype: type) -> np.ndarray:
        return np.concatenate(arrays).astype(dtype) if arrays else np.zeros(0, dtype)

    out = {
        "offsets": offsets,
        "entropy": cat([s.entropy for s in stats], np.float16),
        "tail_mass": cat([s.tail_mass for s in stats], np.float16),
        "sampled_logprob": cat([s.sampled_logprob for s in stats], np.float32),
    }
    if stats and all(s.exact_entropy is not None for s in stats):
        out["exact_entropy"] = cat([s.exact_entropy for s in stats], np.float16)  # type: ignore[misc]
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    return buf.getvalue()


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def token_arrays(npz: Mapping[str, np.ndarray], row: int) -> dict[str, np.ndarray]:
    """The per-token arrays of one record (its `token_stats_row`)."""
    lo, hi = int(npz["offsets"][row]), int(npz["offsets"][row + 1])
    return {k: v[lo:hi] for k, v in npz.items() if k != "offsets"}


# --- units and manifests ----------------------------------------------------------------------


def shard_paths(unit_dir: Path, index: int) -> tuple[Path, Path]:
    stem = f"shard_{index:04d}"
    return unit_dir / f"{stem}.jsonl", unit_dir / f"{stem}.npz"


def _key(index: int) -> str:
    return f"{index:04d}"


def open_unit(
    unit_dir: Path, fingerprint: Mapping[str, Any], create: bool = True
) -> dict[str, Any]:
    """The unit's manifest, checked against the fingerprint; created if missing (unless not
    `create`). Raises FingerprintMismatchError if the unit was made with other settings."""
    path = unit_dir / MANIFEST
    fp = json.loads(canonical_json(fingerprint))
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        old = manifest.get("fingerprint", {})
        if old != fp:
            diff = sorted(k for k in set(old) | set(fp) if old.get(k) != fp.get(k))
            raise FingerprintMismatchError(
                f"{unit_dir} was generated with different settings (differs in: {diff}). "
                "Use a new run name, or delete the unit deliberately."
            )
        return manifest
    manifest = {
        "version": MANIFEST_VERSION,
        "fingerprint": fp,
        "fingerprint_hash": fingerprint_hash(fp),
        "shards": {},
    }
    if create:
        write_json_atomic(path, manifest)
    return manifest


def shard_is_complete(
    unit_dir: Path, manifest: Mapping[str, Any], index: int, prompt_ids: Sequence[str]
) -> bool:
    """Listed in the manifest with these prompt ids first (a --limit run plans a prefix of a
    full shard), and its files exist with the recorded sizes."""
    entry = manifest["shards"].get(_key(index))
    if entry is None:
        return False
    recorded = list(entry["prompt_ids"])
    if recorded[: len(prompt_ids)] != list(prompt_ids):
        return False
    for path, meta in zip(
        shard_paths(unit_dir, index), (entry["jsonl"], entry["npz"]), strict=True
    ):
        if meta is None:
            continue
        if not path.exists() or path.stat().st_size != meta["size"]:
            return False
    return True


def _file_meta(data: bytes) -> dict[str, Any]:
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def write_shard(
    unit_dir: Path,
    manifest: dict[str, Any],
    index: int,
    prompt_ids: Sequence[str],
    records: Sequence[Mapping[str, Any]],
    stats: Sequence[TokenStats] | None,
    completed_at: str,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Write one shard's files, then record it in the manifest (mutated and saved). `extra`
    adds fields to the manifest entry (verdict shards record their generation shard)."""
    jsonl_path, npz_path = shard_paths(unit_dir, index)
    npz_meta = None
    if stats is not None:
        if len(stats) != len(records):
            raise ValueError("one TokenStats per record expected")
        data = npz_bytes(stats)
        write_bytes_atomic(npz_path, data)
        npz_meta = _file_meta(data)
    data = jsonl_bytes(records)
    write_bytes_atomic(jsonl_path, data)
    manifest["shards"][_key(index)] = {
        "prompt_ids": list(prompt_ids),
        "n_records": len(records),
        "jsonl": _file_meta(data),
        "npz": npz_meta,
        "completed_at": completed_at,
        **(extra or {}),
    }
    write_json_atomic(unit_dir / MANIFEST, manifest)


def completed_shard_files(unit_dir: Path) -> list[Path]:
    """The .jsonl files the unit's manifest lists as complete, in shard order."""
    path = unit_dir / MANIFEST
    if not path.exists():
        return []
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return [shard_paths(unit_dir, int(k))[0] for k in sorted(manifest["shards"])]
