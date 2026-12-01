"""Helpers for the kill/restart tests: kill a run midway and compare two output trees."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path

from homog.generate.records import VOLATILE_FIELDS
from homog.generate.shards import MANIFEST, read_jsonl, read_npz


def completed_shards(root: Path) -> int:
    n = 0
    for m in root.rglob(MANIFEST):
        try:
            n += len(json.loads(m.read_text(encoding="utf-8"))["shards"])
        except (OSError, json.JSONDecodeError):
            continue  # being replaced right now
    return n


def run_and_kill(
    cmd: list[str],
    root: Path,
    after: int,
    total: int,
    timeout_s: float,
    env: dict[str, str] | None = None,
) -> None:
    """Start `cmd`, SIGKILL it once `after` shards are complete, and check it was mid-run."""
    env = {**os.environ, **(env or {})}
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read().decode() if proc.stderr else ""
                raise AssertionError(f"run ended (code {proc.returncode}) before the kill:\n{err}")
            if completed_shards(root) >= after:
                proc.send_signal(signal.SIGKILL)
                proc.wait(timeout=30)
                break
            time.sleep(0.02)
        else:
            raise AssertionError("no shard completed before the timeout")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    done = completed_shards(root)
    assert after <= done < total, f"killed with {done} of {total} shards done; not midway"


def snapshot(root: Path, volatile: Iterable[str] = VOLATILE_FIELDS) -> dict[str, object]:
    """Every shard of every unit: records minus volatile fields, and the per-token arrays."""
    skip = set(volatile)
    out: dict[str, object] = {}
    for jsonl in sorted(root.rglob("shard_*.jsonl")):
        rel = str(jsonl.relative_to(root))
        out[rel] = [{k: v for k, v in r.items() if k not in skip} for r in read_jsonl(jsonl)]
        npz = jsonl.with_suffix(".npz")
        if npz.exists():
            out[rel + ":npz"] = {k: v.tobytes() for k, v in read_npz(npz).items()}
    return out


def assert_same_and_complete(
    resumed: Path,
    clean: Path,
    per_unit: dict[str, int],
    volatile: Iterable[str] = VOLATILE_FIELDS,
) -> None:
    """Identical shards to an uninterrupted run, every sample exactly once, no temp files."""
    a, b = snapshot(resumed, volatile), snapshot(clean, volatile)
    assert sorted(a) == sorted(b)
    for key in a:
        assert a[key] == b[key], f"{key} differs from the uninterrupted run"
    for unit, expected in per_unit.items():
        recs = [r for f in sorted((resumed / unit).glob("shard_*.jsonl")) for r in read_jsonl(f)]
        keys = [(r["prompt_id"], r["sample_idx"]) for r in recs]
        assert len(keys) == len(set(keys)) == expected, unit
    leftovers = [p for p in resumed.rglob(".*") if ".tmp-" in p.name]
    assert not leftovers, leftovers
