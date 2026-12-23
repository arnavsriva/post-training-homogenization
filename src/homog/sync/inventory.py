"""What a results tree holds: files with sizes (and sha256 if asked), and per unit directory its
manifest. Stdlib only: it runs on the laptop, on Colab and inside a Modal container.

A unit directory holds manifest.json listing its shards (D-039). On the Modal Volume a unit
Colab extended after Modal wrote it may also hold manifest.<tag>.json files: the sync never
overwrites a file there (D-076), so it adds the merged manifest under a new name. A unit's
manifest is the union of the shards these files list; they must share one fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MANIFEST = "manifest.json"
# Never synced: the embedding cache (rebuilt from the shards) and the Drive queue's own state.
EXCLUDED_TOP = ("embeddings", "queue")
# Written only by the Modal share: never pushed up, and replaced on Drive when they change.
MODAL_OWNED = ("modal/", "usage/modal/")
_TMP = re.compile(r"^\..*\.tmp-")  # atomic-write temp files
_SHARD = re.compile(r"^shard_(\d{4})\.(jsonl|npz)$")
_VERSIONED = re.compile(r"\.v[0-9a-f]{8}\.[^/.]+$")  # an earlier file's later version (D-076)


def is_versioned(rel: str) -> bool:
    """A later version of a file the Volume already had, uploaded under its own name."""
    return bool(_VERSIONED.search(rel))


def is_manifest_name(name: str) -> bool:
    return name == MANIFEST or (name.startswith("manifest.") and name.endswith(".json"))


def is_excluded(rel: str) -> bool:
    parts = rel.split("/")
    return parts[0] in EXCLUDED_TOP or any(_TMP.match(p) for p in parts) or "__pycache__" in parts


def is_modal_owned(rel: str) -> bool:
    return any(rel.startswith(p) for p in MODAL_OWNED)


def shard_files(key: str, entry: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """(file name, {size, sha256}) of a manifest entry's files."""
    out = []
    for ext in ("jsonl", "npz"):
        meta = entry.get(ext)
        if meta is not None:
            out.append((f"shard_{key}.{ext}", meta))
    return out


def run_prefixes(run: str) -> list[str]:
    """Where a run's results live in the output root."""
    return [run, f"verdicts/{run}", f"verdicts/{run}_name_tolerant", f"metrics/{run}",
            f"checks/{run}", f"reruns/{run}"]  # fmt: skip


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass
class Inventory:
    files: dict[str, int] = field(default_factory=dict)  # rel path -> size
    sha256: dict[str, str] = field(default_factory=dict)  # rel path -> sha256, when hashed
    manifests: dict[str, dict[str, Any]] = field(default_factory=dict)  # unit dir -> merged
    manifest_files: dict[str, list[str]] = field(default_factory=dict)  # unit dir -> names
    problems: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {"files": self.files, "sha256": self.sha256, "manifests": self.manifests,
                "manifest_files": self.manifest_files, "problems": self.problems}  # fmt: skip

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Inventory:
        return cls(d["files"], d.get("sha256", {}), d["manifests"], d["manifest_files"],
                   d.get("problems", []))  # fmt: skip

    def shard_rels(self) -> set[str]:
        """Every file a manifest lists."""
        out = set()
        for unit, m in self.manifests.items():
            for key, entry in m["shards"].items():
                out |= {f"{unit}/{name}" for name, _ in shard_files(key, entry)}
        return out

    def generic_files(self) -> list[str]:
        """Files that are neither manifests nor files of a unit's shards."""
        listed = self.shard_rels()
        out = []
        for rel in self.files:
            parent, _, name = rel.rpartition("/")
            if is_manifest_name(name) and parent in self.manifests:
                continue
            if rel in listed or (parent in self.manifests and _SHARD.match(name)):
                continue
            out.append(rel)
        return sorted(out)


def merge_manifests(docs: Sequence[tuple[str, dict[str, Any]]]) -> tuple[dict[str, Any], str]:
    """The union of a unit's manifests (manifest.json first); a problem if fingerprints differ
    or one shard is listed with different files."""
    docs = sorted(docs, key=lambda d: (d[0] != MANIFEST, d[0]))
    base = dict(docs[0][1])
    shards = dict(base["shards"])
    problem = ""
    for name, doc in docs[1:]:
        if doc.get("fingerprint_hash") != base.get("fingerprint_hash"):
            problem = f"{name}: fingerprint differs from {docs[0][0]}"
            continue
        for key, entry in doc["shards"].items():
            if key in shards and _files(shards[key]) != _files(entry):
                problem = f"{name}: shard {key} differs from {docs[0][0]}"
                continue
            shards.setdefault(key, entry)
    base["shards"] = dict(sorted(shards.items()))
    return base, problem


def _files(entry: dict[str, Any]) -> tuple[Any, ...]:
    return tuple((e or {}).get("sha256") for e in (entry.get("jsonl"), entry.get("npz")))


def scan(base: Path, only: Iterable[str] | None = None, hashes: str = "none") -> Inventory:
    """Walk `base` (or only the given relative prefixes). hashes: none, generic (files outside
    the units' shards: inputs, check reports, logs, usage) or all."""
    inv = Inventory()
    tops = [base / p for p in only] if only else [base]
    for top in tops:
        if top.is_file():
            _add(inv, base, top)
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            d = Path(dirpath)
            rel_dir = d.relative_to(base).as_posix()
            dirnames[:] = sorted(n for n in dirnames
                                 if not is_excluded(f"{rel_dir}/{n}".lstrip("./")))  # fmt: skip
            for name in sorted(filenames):
                _add(inv, base, d / name)
    by_unit: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for rel in list(inv.files):
        parent, _, name = rel.rpartition("/")
        if is_manifest_name(name):
            try:
                doc = json.loads((base / rel).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                inv.problems.append(f"{rel}: unreadable manifest ({exc})")
                continue
            if isinstance(doc, dict) and "shards" in doc and "fingerprint" in doc:
                by_unit.setdefault(parent, []).append((name, doc))
    for unit, docs in by_unit.items():
        merged, problem = merge_manifests(docs)
        inv.manifests[unit] = merged
        inv.manifest_files[unit] = sorted(n for n, _ in docs)
        if problem:
            inv.problems.append(f"{unit}/{problem}")
    if hashes != "none":
        want = set(inv.files) if hashes == "all" else set(inv.generic_files())
        for rel in sorted(want):
            inv.sha256[rel] = sha256_file(base / rel)
    return inv


def _add(inv: Inventory, base: Path, path: Path) -> None:
    rel = path.relative_to(base).as_posix()
    if is_excluded(rel) or path.is_symlink() or not path.is_file():
        return
    inv.files[rel] = path.stat().st_size
