"""A dated zip of a run folder with checksums (D-076): backups/<run>_<date>.zip holds every file
and SHA256SUMS (each file's sha256), and backups/<run>_<date>.zip.sha256 the zip's own."""

from __future__ import annotations

import zipfile
from datetime import UTC, datetime
from pathlib import Path

from homog.sync.engine import verify_tree
from homog.sync.inventory import scan, sha256_file


def snapshot(folder: Path, out_dir: Path, name: str, force: bool = False) -> tuple[Path, Path]:
    inv = scan(folder, hashes="all")
    problems = verify_tree(inv) + inv.problems
    if problems and not force:
        listed = "\n  ".join(problems[:20])
        raise SystemExit("not snapshotting a folder whose shards disagree with their manifests "
                         f"(--force to zip it anyway):\n  {listed}")  # fmt: skip
    if not inv.files:
        raise SystemExit(f"{folder} holds no files")
    out_dir.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    zip_path = out_dir / f"{name}_{date}.zip"
    n = 2
    while zip_path.exists():  # never overwrite a backup
        zip_path = out_dir / f"{name}_{date}-{n}.zip"
        n += 1
    sums = "".join(f"{inv.sha256[rel]}  {rel}\n" for rel in sorted(inv.files))
    with zipfile.ZipFile(zip_path, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(inv.files):
            zf.write(folder / rel, arcname=rel)
        zf.writestr("SHA256SUMS", sums)
    sha_path = zip_path.with_name(zip_path.name + ".sha256")
    sha_path.write_text(f"{sha256_file(zip_path)}  {zip_path.name}\n", encoding="utf-8")
    return zip_path, sha_path


def verify_snapshot(zip_path: Path) -> list[str]:
    """Problems with a snapshot: its own checksum, then each file against SHA256SUMS."""
    import hashlib

    out = []
    sha_file = zip_path.with_name(zip_path.name + ".sha256")
    if sha_file.exists() and sha_file.read_text().split()[0] != sha256_file(zip_path):
        out.append(f"{zip_path.name}: sha256 differs from {sha_file.name}")
    with zipfile.ZipFile(zip_path) as zf:
        sums = dict(line.split("  ", 1)[::-1] for line in
                    zf.read("SHA256SUMS").decode().splitlines() if line)  # fmt: skip
        for rel, sha in sums.items():
            if hashlib.sha256(zf.read(rel)).hexdigest() != sha:
                out.append(f"{rel}: sha256 differs from SHA256SUMS")
    return out
