"""Compare the copies of the results (D-076): shard lists and checksums across the Modal
Volume, Drive and the laptop, and anything missing or different."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from homog.sync.engine import verify_tree
from homog.sync.inventory import Inventory, is_modal_owned, is_versioned, shard_files


@dataclass
class Comparison:
    stores: list[str]
    lines: list[str] = field(default_factory=list)
    differences: int = 0


def _shard_shas(inv: Inventory, unit: str) -> dict[str, tuple[str | None, ...]]:
    """shard key -> the files' actual sha256 (or the manifest's, where not hashed)."""
    out = {}
    for key, entry in inv.manifests[unit]["shards"].items():
        shas = []
        for name, meta in shard_files(key, entry):
            rel = f"{unit}/{name}"
            shas.append(inv.sha256.get(rel, meta["sha256"]) if rel in inv.files else None)
        out[key] = tuple(shas)
    return out


def compare(invs: Mapping[str, Inventory], compare_other_files: bool = True) -> Comparison:
    names = list(invs)
    c = Comparison(names)
    for n, inv in invs.items():
        n_shards = sum(len(m["shards"]) for m in inv.manifests.values())
        size = sum(inv.files.values()) / 2**20
        c.lines.append(f"{n}: {len(inv.manifests)} units, {n_shards} shards, {len(inv.files)} "
                       f"files, {size:.1f} MiB")  # fmt: skip
        for p in verify_tree(inv) + inv.problems:
            c.lines.append(f"  !! {n}: {p}")
            c.differences += 1
    units = sorted(set().union(*(inv.manifests for inv in invs.values())))
    for unit in units:
        have = {n: _shard_shas(inv, unit) for n, inv in invs.items() if unit in inv.manifests}
        for n in names:
            if n not in have:
                c.lines.append(f"  MISSING in {n}: unit {unit}")
                c.differences += 1
        keys = sorted(set().union(*(set(v) for v in have.values())))
        for key in keys:
            vals = {n: v.get(key) for n, v in have.items()}
            lacking = [n for n, v in vals.items() if v is None]
            if lacking:
                c.lines.append(f"  MISSING in {', '.join(lacking)}: {unit} shard {key}")
                c.differences += 1
            present = {v for v in vals.values() if v is not None}
            if len(present) > 1:
                c.lines.append(f"  DIFFERENT: {unit} shard {key}: "
                               + "; ".join(f"{n} {v}" for n, v in vals.items()))  # fmt: skip
                c.differences += 1
    if compare_other_files:
        files = sorted(set().union(*(set(inv.generic_files()) for inv in invs.values())))
        for rel in files:
            if is_versioned(rel) or is_modal_owned(rel):
                continue
            vals = {n: (inv.sha256.get(rel) if rel in inv.files else None)
                    for n, inv in invs.items()}  # fmt: skip
            lacking = [n for n, v in vals.items() if v is None]
            if lacking:
                c.lines.append(f"  MISSING in {', '.join(lacking)}: {rel}")
                c.differences += 1
            elif len(set(vals.values())) > 1:
                c.lines.append(f"  DIFFERENT: {rel}")
                c.differences += 1
    c.lines.append(f"{c.differences} differences" if c.differences
                   else f"all {len(names)} copies match: {len(units)} units")  # fmt: skip
    return c
