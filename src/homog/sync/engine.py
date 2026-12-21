"""Copy what one results tree has and another lacks, unit by unit (D-076).

For each unit directory of the source:
- a destination unit with another fingerprint is a conflict: left alone, reported;
- each shard the destination lacks (or holds with other sizes, on a store that may replace)
  is fetched and checked against the sha256 its manifest records; a file that fails is not
  copied and is reported;
- a shard both list with different checksums is a conflict: the destination's stays;
- the shard files are written before the manifest that lists them. On the Volume a unit that
  already has a manifest gets the merged one as manifest.<tag>.json, since nothing there is
  overwritten; elsewhere manifest.json is replaced by the merged one.
Other files (inputs.jsonl, check reports, logs, usage, the Modal ledger) are copied when the
destination lacks them. One that differs is replaced only where the source owns it (the Modal
ledger and usage, on their way to Drive); on the Volume a changed file gets a versioned name
(<stem>.v<sha8><suffix>); elsewhere it is reported and left.

Re-running is a no-op once the destination has everything.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from homog.sync.inventory import (
    MANIFEST,
    Inventory,
    is_modal_owned,
    sha256_file,
    shard_files,
)
from homog.sync.stores import Store


@dataclass
class SyncReport:
    source: str
    dest: str
    units_new: int = 0
    units_extended: int = 0
    shards_copied: int = 0
    files_copied: int = 0
    bytes_copied: int = 0
    manifests_written: list[str] = field(default_factory=list)
    versioned: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    bad: list[str] = field(default_factory=list)  # failed their checksum

    def lines(self) -> list[str]:
        out = [f"== {self.source} -> {self.dest} ==",
               f"units: {self.units_new} new, {self.units_extended} extended; "
               f"{self.shards_copied} shard files and {self.files_copied} other files copied "
               f"({self.bytes_copied / 2**20:.1f} MiB)"]  # fmt: skip
        for title, items in (("manifests written", self.manifests_written),
                             ("versioned (the Volume keeps the earlier file)", self.versioned),
                             ("CONFLICTS (left alone)", self.conflicts),
                             ("skipped", self.skipped),
                             ("FAILED CHECKSUM (not copied)", self.bad)):  # fmt: skip
            if items:
                out.append(f"{title}: {len(items)}")
                out += [f"  {x}" for x in items[:20]]
                if len(items) > 20:
                    out.append(f"  ... and {len(items) - 20} more")
        return out

    @property
    def ok(self) -> bool:
        return not self.conflicts and not self.bad


def _tag() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def sync(
    src: Store,
    dst: Store,
    only: Sequence[str] | None = None,
    skip_units: set[str] | None = None,
    push_owned: bool = True,
    dry_run: bool = False,
    staging_root: Path | None = None,
    exclude: Callable[[str], bool] | None = None,
) -> SyncReport:
    """Copy src's results missing from dst. `push_owned`: whether the Modal-owned files (the
    ledger, Modal's usage logs) go along (not on the way up to the Volume). `exclude`: other
    files (not units) to leave where they are."""
    rep = SyncReport(src.name, dst.name)
    s_inv = src.inventory(only, "generic")
    d_inv = dst.inventory(only, "generic")
    skip_units = skip_units or set()
    shard_jobs: list[tuple[str, str, str]] = []  # (rel, expected sha256, unit)
    manifest_out: dict[str, tuple[str, dict[str, Any]]] = {}  # unit -> (file name, doc)
    for unit, sm in sorted(s_inv.manifests.items()):
        if unit in skip_units:
            rep.skipped.append(f"{unit}: its job is running on this side")
            continue
        dm = d_inv.manifests.get(unit)
        if dm is not None and dm.get("fingerprint_hash") != sm.get("fingerprint_hash"):
            rep.conflicts.append(f"{unit}: different fingerprint")
            continue
        need: dict[str, dict[str, Any]] = {}
        for key, entry in sm["shards"].items():
            files = shard_files(key, entry)
            if not all(s_inv.files.get(f"{unit}/{n}") == meta["size"] for n, meta in files):
                rep.skipped.append(f"{unit}/shard {key}: the source's files are incomplete")
                continue
            have = (dm or {}).get("shards", {}).get(key)
            if have is not None and _shas(have) != _shas(entry):
                rep.conflicts.append(f"{unit}/shard {key}: both list it, with other checksums")
                continue
            present = all(d_inv.files.get(f"{unit}/{n}") == meta["size"] for n, meta in files)
            if have is not None and present:
                continue
            if have is None and present and not dst.replaces:
                # uploaded by a sync that stopped before its manifest: list them (by size;
                # check_copies.py compares their checksums)
                need[key] = entry
                continue
            for n, meta in files:
                if d_inv.files.get(f"{unit}/{n}") == meta["size"] and not dst.replaces:
                    continue
                shard_jobs.append((f"{unit}/{n}", meta["sha256"], unit))
            need[key] = entry
        if not need:
            continue
        if dm is None:
            rep.units_new += 1
            manifest_out[unit] = (MANIFEST, sm if len(need) == len(sm["shards"]) else
                                  {**sm, "shards": dict(sorted(need.items()))})  # fmt: skip
        else:
            rep.units_extended += 1
            merged = {**dm, "shards": dict(sorted({**dm["shards"], **need}.items()))}
            name = MANIFEST if dst.replaces else f"manifest.sync-{_tag()}.json"
            manifest_out[unit] = (name, merged)
    generic: list[tuple[str, str]] = []  # (source rel, destination rel)
    for rel in s_inv.generic_files():
        owned = is_modal_owned(rel)
        if (owned and not push_owned) or (exclude is not None and exclude(rel)):
            continue
        if rel not in d_inv.files:
            generic.append((rel, rel))
            continue
        s_sha, d_sha = s_inv.sha256.get(rel), d_inv.sha256.get(rel)
        if s_sha == d_sha:
            continue
        if not dst.replaces:
            versioned = _versioned(rel, s_sha or "")
            if versioned not in d_inv.files:
                generic.append((rel, versioned))
                rep.versioned.append(versioned)
        elif owned:
            generic.append((rel, rel))
        else:
            rep.conflicts.append(f"{rel}: differs (the destination's copy is kept)")
    if dry_run:
        rep.shards_copied = len({u for _, _, u in shard_jobs})
        rep.files_copied = len(generic)
        rep.manifests_written = [f"{u}/{n} (dry run)" for u, (n, _) in manifest_out.items()]
        return rep
    with tempfile.TemporaryDirectory(dir=staging_root) as tmp:
        staging = Path(tmp)
        rels = [r for r, _, _ in shard_jobs] + [s for s, _ in generic]
        src.fetch(rels, s_inv.files, staging)
        bad_units: set[str] = set()
        for rel, sha, unit in shard_jobs:
            got = sha256_file(staging / rel) if (staging / rel).exists() else None
            if got != sha:
                rep.bad.append(f"{rel}: sha256 {got} != manifest {sha}")
                bad_units.add(unit)
        good = [(r, u) for r, _, u in shard_jobs if u not in bad_units]
        dst.put(staging, [r for r, _ in good])
        rep.shards_copied = len(good)
        rep.bytes_copied += sum(s_inv.files[r] for r, _ in good)
        # generic files under their destination names
        for s_rel, d_rel in generic:
            if s_rel != d_rel:
                (staging / d_rel).parent.mkdir(parents=True, exist_ok=True)
                (staging / s_rel).rename(staging / d_rel)
        dst.put(staging, [d for _, d in generic])
        rep.files_copied = len(generic)
        rep.bytes_copied += sum(s_inv.files[s] for s, _ in generic)
        # manifests last
        mrels = []
        for unit, (name, doc) in manifest_out.items():
            if unit in bad_units:
                continue
            rel = f"{unit}/{name}"
            (staging / rel).parent.mkdir(parents=True, exist_ok=True)
            (staging / rel).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n",
                                       encoding="utf-8")  # fmt: skip
            mrels.append(rel)
        dst.put(staging, mrels)
        rep.manifests_written = mrels
    return rep


def _shas(entry: dict[str, Any]) -> tuple[Any, ...]:
    return tuple((e or {}).get("sha256") for e in (entry.get("jsonl"), entry.get("npz")))


def _versioned(rel: str, sha: str) -> str:
    p = Path(rel)
    return str(p.with_name(f"{p.stem}.v{sha[:8]}{p.suffix}"))


def verify_tree(inv: Inventory) -> list[str]:
    """Shard files whose size (or sha256, when hashed) disagrees with their manifest."""
    out = []
    for unit, m in sorted(inv.manifests.items()):
        for key, entry in m["shards"].items():
            for name, meta in shard_files(key, entry):
                rel = f"{unit}/{name}"
                if rel not in inv.files:
                    out.append(f"{rel}: listed, missing")
                elif inv.files[rel] != meta["size"]:
                    out.append(f"{rel}: size {inv.files[rel]} != manifest {meta['size']}")
                elif rel in inv.sha256 and inv.sha256[rel] != meta["sha256"]:
                    out.append(f"{rel}: sha256 differs from its manifest")
    return out
