"""Resumable, idempotent shard storage (D-011, D-035).

Layout under <output_root>/<experiment>/:
    <model_slug>/<task>-<split>/inputs.jsonl.gz          exact model inputs, one per prompt
    <model_slug>/<task>-<split>/<decoder>/_unit.json      run fingerprint of the unit
    <model_slug>/<task>-<split>/<decoder>/shard_00000.jsonl.gz
    <model_slug>/<task>-<split>/<decoder>/shard_00000.done.json

Every file is written to a temporary name and renamed. A shard counts as complete only when
its `.done.json` marker matches the unit fingerprint, the expected record count and the shard
file's size. A shard without a valid marker is regenerated; seeds are deterministic.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_SHA = re.compile(r"^[0-9a-f]{40}$")


class FingerprintMismatchError(RuntimeError):
    """An existing unit was produced with different settings; refuse to mix them."""


def model_slug(model_id: str, revision: str) -> str:
    label = revision[:12] if _SHA.match(revision) else revision
    return f"{model_id.replace('/', '__')}@{label}"


def task_dir(root: Path, experiment: str, slug: str, task: str, split: str) -> Path:
    return root / experiment / slug / f"{task}-{split}"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint_hash(fingerprint: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(fingerprint).encode()).hexdigest()[:16]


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


def write_json_atomic(path: Path, obj: Any) -> None:
    write_bytes_atomic(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def gzip_jsonl(rows: Iterable[Mapping[str, Any]]) -> bytes:
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    return gzip.compress(body, mtime=0)  # mtime 0: identical rows give identical bytes


def read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def ensure_unit_manifest(
    unit_dir: Path, fingerprint: Mapping[str, Any], create: bool = True
) -> str:
    """Check an existing `_unit.json` against the fingerprint, or create it. Returns the hash."""
    path = unit_dir / "_unit.json"
    expected = {"fingerprint": dict(fingerprint), "hash": fingerprint_hash(fingerprint)}
    if path.exists():
        found = json.loads(path.read_text(encoding="utf-8"))
        if found != json.loads(canonical_json(expected)):
            old = found.get("fingerprint", {})
            diff = sorted(
                k
                for k in set(old) | set(fingerprint)
                if old.get(k) != expected["fingerprint"].get(k)
            )
            raise FingerprintMismatchError(
                f"{unit_dir} was generated with different settings (differs in: {diff}). "
                "Use a new experiment name, or delete the unit deliberately."
            )
        return expected["hash"]
    if create:
        write_json_atomic(path, expected)
    return expected["hash"]


def shard_paths(unit_dir: Path, index: int) -> tuple[Path, Path]:
    stem = f"shard_{index:05d}"
    return unit_dir / f"{stem}.jsonl.gz", unit_dir / f"{stem}.done.json"


def shard_is_complete(unit_dir: Path, index: int, fp_hash: str, n_records: int) -> bool:
    shard, done = shard_paths(unit_dir, index)
    if not (shard.exists() and done.exists()):
        return False
    try:
        marker = json.loads(done.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        marker.get("fingerprint_hash") == fp_hash
        and marker.get("n_records") == n_records
        and marker.get("size") == shard.stat().st_size
    )


def write_shard(unit_dir: Path, index: int, records: list[Mapping[str, Any]], fp_hash: str) -> None:
    shard, done = shard_paths(unit_dir, index)
    data = gzip_jsonl(records)
    write_bytes_atomic(shard, data)
    write_json_atomic(
        done,
        {
            "fingerprint_hash": fp_hash,
            "n_records": len(records),
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    )
