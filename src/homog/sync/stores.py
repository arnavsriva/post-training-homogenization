"""Where a copy of the results lives: a local folder (Google Drive's mount on Colab, Drive for
desktop's mirror on the Mac, ./results/<run>) or the Modal output Volume.

The Volume is reached through the `modal` CLI (its SDK pins a protobuf the project's stack
does not take, D-076): `modal run modal_app.py::inventory` lists it, `::pack` downloads files
as one tar per batch, `modal volume put` uploads, and never with --force, so nothing on the
Volume is ever overwritten. The CLI is `modal` on PATH, or $HOMOG_MODAL_BIN.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from homog.sync.inventory import Inventory, scan

MODAL_BIN_ENV = "HOMOG_MODAL_BIN"
PACK_BYTES = 256 * 2**20  # one download batch from the Volume


class Store(Protocol):
    name: str
    replaces: bool  # may an existing file be replaced (never on the Volume)

    def inventory(self, only: Sequence[str] | None, hashes: str) -> Inventory: ...

    def fetch(self, rels: Sequence[str], sizes: dict[str, int], staging: Path) -> None: ...

    def put(self, staging: Path, rels: Sequence[str]) -> None: ...


class LocalStore:
    def __init__(self, base: Path, name: str | None = None) -> None:
        self.base = base.expanduser()
        self.name = name or str(self.base)
        self.replaces = True

    def inventory(self, only: Sequence[str] | None, hashes: str) -> Inventory:
        return scan(self.base, only, hashes)

    def fetch(self, rels: Sequence[str], sizes: dict[str, int], staging: Path) -> None:
        for rel in rels:
            dst = staging / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.base / rel, dst)

    def put(self, staging: Path, rels: Sequence[str]) -> None:
        """Each file copied to a temp name next to its target, then renamed over it."""
        for rel in rels:
            dst = self.base / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.tmp-sync-{os.getpid()}")
            shutil.copyfile(staging / rel, tmp)
            os.replace(tmp, dst)


Runner = Callable[[Sequence[str]], None]


def _run(cmd: Sequence[str]) -> None:
    proc = subprocess.run(list(cmd), capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"`{' '.join(cmd[:4])} ...` failed ({proc.returncode}):\n{tail}")


class ModalStore:
    def __init__(
        self,
        volume: str,
        app_file: Path,
        prefix: str = "",
        modal_bin: str | None = None,
        run: Runner = _run,
        fetch_with: str = "pack",
    ) -> None:
        """fetch_with: "pack" (one tar per batch, via modal_app.py::pack) or "get" (`modal volume
        get`: a unit directory per call, other files one by one)."""
        self.volume = volume
        self.app_file = app_file
        self.prefix = prefix.strip("/")
        self.bin = modal_bin or os.environ.get(MODAL_BIN_ENV) or "modal"
        self.name = f"modal:{volume}/{self.prefix}"
        self.replaces = False
        self.run = run
        self.fetch_with = fetch_with

    def _entry(self, fn: str) -> list[str]:
        return [self.bin, "run", "-q", f"{self.app_file}::{fn}"]

    def inventory(self, only: Sequence[str] | None, hashes: str) -> Inventory:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "inventory.json"
            args = ["--prefix", self.prefix, "--only", ",".join(only or ()), "--hashes", hashes]
            self.run([*self._entry("inventory"), *args, "--out", str(out)])
            return Inventory.from_json(json.loads(out.read_text(encoding="utf-8")))

    def fetch(self, rels: Sequence[str], sizes: dict[str, int], staging: Path) -> None:
        if self.fetch_with == "get":
            return self._fetch_get(rels, staging)
        batches: list[list[str]] = [[]]
        total = 0
        for rel in rels:
            if batches[-1] and total + sizes.get(rel, 0) > PACK_BYTES:
                batches.append([])
                total = 0
            batches[-1].append(rel)
            total += sizes.get(rel, 0)
        with tempfile.TemporaryDirectory() as tmp:
            for i, batch in enumerate(b for b in batches if b):
                lst = Path(tmp) / f"list_{i}.txt"
                lst.write_text("\n".join(batch) + "\n", encoding="utf-8")
                tar = Path(tmp) / f"pack_{i}.tar"
                self.run([*self._entry("pack"), "--prefix", self.prefix, "--list-file", str(lst),
                          "--out", str(tar)])  # fmt: skip
                extract(tar, staging, set(batch))

    def _remote(self, rel: str) -> str:
        return f"/{self.prefix}/{rel}" if self.prefix else f"/{rel}"

    def _fetch_get(self, rels: Sequence[str], staging: Path) -> None:
        """`modal volume get` a shard directory at a time (its files are all wanted, or nearly);
        other files one at a time (their directories hold whole units below them)."""
        by_dir: dict[str, list[str]] = {}
        single: list[str] = []
        for rel in rels:
            parent, _, name = rel.rpartition("/")
            if name.startswith("shard_") or name.startswith("manifest"):
                by_dir.setdefault(parent, []).append(rel)
            else:
                single.append(rel)
        with tempfile.TemporaryDirectory() as tmp:
            for i, (d, wanted) in enumerate(sorted(by_dir.items())):
                dest = Path(tmp) / f"d{i}"
                dest.mkdir()
                self.run([self.bin, "volume", "get", "--force", self.volume, self._remote(d),
                          str(dest)])  # fmt: skip
                for rel in wanted:
                    _place(dest, rel, staging)
            for i, rel in enumerate(single):
                dest = Path(tmp) / f"f{i}"
                dest.mkdir()
                self.run([self.bin, "volume", "get", "--force", self.volume, self._remote(rel),
                          str(dest)])  # fmt: skip
                _place(dest, rel, staging)

    def put(self, staging: Path, rels: Sequence[str]) -> None:
        """Upload the staged files in one call. `modal volume put` without --force refuses a
        file that exists, so nothing is overwritten."""
        if not rels:
            return
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "tree"
            for rel in rels:
                dst = tree / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(staging / rel, dst)
            remote = f"/{self.prefix}/" if self.prefix else "/"
            for top in sorted(p.name for p in tree.iterdir()):
                self.run([self.bin, "volume", "put", self.volume, str(tree / top),
                          f"{remote}{top}"])  # fmt: skip


def _place(downloaded: Path, rel: str, staging: Path) -> None:
    """Move a file `modal volume get` wrote somewhere under `downloaded` (at its full path, or
    under its directory's name, or bare) to staging/rel."""
    name = rel.rpartition("/")[2]
    parent = rel.rpartition("/")[0].rpartition("/")[2]
    for cand in (downloaded / rel, downloaded / parent / name, downloaded / name):
        if cand.is_file():
            dst = staging / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(cand, dst)
            return
    found = [p for p in downloaded.rglob(name) if p.is_file()]
    if len(found) == 1:
        dst = staging / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(found[0], dst)


def extract(tar_path: Path, staging: Path, expected: set[str]) -> None:
    """Unpack only the expected regular files, refusing paths that leave the staging dir."""
    root = staging.resolve()
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if m.name not in expected or not m.isfile():
                continue
            dst = (staging / m.name).resolve()
            if root not in dst.parents:
                raise ValueError(f"unsafe path in pack: {m.name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            assert src is not None
            with dst.open("wb") as fh:
                shutil.copyfileobj(src, fh)
