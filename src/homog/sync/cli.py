"""The results CLIs (D-076): scripts/sync_results.py, pull_results.py, check_copies.py and
snapshot.py are thin wrappers over these.

A Drive root is a path: Colab's mount (/content/drive/MyDrive/...), or on the Mac the Google
Drive for desktop mirror (~/Library/CloudStorage/GoogleDrive-<account>/My Drive/...; a `*` in
the path is expanded and must match one folder). It defaults to $HOMOG_OUTPUT_ROOT.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from homog.modal_share.settings import load_modal_settings
from homog.sync.copies import compare
from homog.sync.drive import apply_modal_state, fill_pending_copies, live_units, pending_copies
from homog.sync.engine import sync
from homog.sync.inventory import is_versioned, run_prefixes
from homog.sync.snapshot import snapshot, verify_snapshot
from homog.sync.stores import LocalStore, ModalStore

REPO = Path(__file__).resolve().parents[3]


def resolve_root(arg: str | None, what: str = "--drive-root") -> Path:
    raw = arg or os.environ.get("HOMOG_OUTPUT_ROOT")
    if not raw:
        raise SystemExit(f"give {what} (or set HOMOG_OUTPUT_ROOT)")
    path = os.path.expanduser(raw)
    if any(ch in path for ch in "*?["):
        hits = sorted(glob.glob(path))
        if len(hits) != 1:
            raise SystemExit(f"{raw!r} matches {len(hits)} folders: {hits[:5]}")
        path = hits[0]
    return Path(path)


def _modal_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--modal-prefix", default="", help="a Volume folder as the root (modal_test)")
    p.add_argument("--modal-bin", default=None, help="the modal CLI (default $HOMOG_MODAL_BIN)")
    p.add_argument("--app-file", type=Path, default=REPO / "modal_app.py")
    p.add_argument("--volume", default=None, help="default: configs/modal.yaml output_volume")


def _modal_store(args: argparse.Namespace, fetch_with: str = "pack") -> ModalStore:
    volume = args.volume or load_modal_settings(REPO / "configs" / "modal.yaml").output_volume
    return ModalStore(volume, args.app_file, args.modal_prefix, args.modal_bin,
                      fetch_with=fetch_with)  # fmt: skip


def _only(args: argparse.Namespace) -> list[str] | None:
    out = list(args.only or [])
    for run in args.run or []:
        out += run_prefixes(run)
    return out or None


def sync_main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Copy results between the Modal Volume and Drive.")
    way = p.add_mutually_exclusive_group(required=True)
    way.add_argument("--modal-to-drive", action="store_true",
                     help="Modal's shards into the Drive layout; then mark Modal jobs done, move "
                          "handed-over jobs to Colab, fill the pending-copy jobs")  # fmt: skip
    way.add_argument(
        "--drive-to-modal",
        action="store_true",
        help="Colab's shards up to the Volume (never overwriting a file there)",
    )
    p.add_argument("--drive-root", default=None)
    _modal_args(p)
    p.add_argument("--run", action="append", help="only this run's folders (repeatable)")
    p.add_argument("--only", action="append", help="only this relative folder (repeatable)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-queue", action="store_true", help="copy only; leave the Drive queue")
    p.add_argument("--no-fill-copies", action="store_true")
    args = p.parse_args(argv)
    drive = LocalStore(resolve_root(args.drive_root), "drive")
    modal = _modal_store(args)
    only = _only(args)
    skip = live_units(drive.base, REPO)
    if args.modal_to_drive:

        def drive_owned(rel: str) -> bool:  # the Volume's copies of Drive's own files
            return is_versioned(rel) or rel == "usage.jsonl"

        rep = sync(modal, drive, only, skip, push_owned=True, dry_run=args.dry_run,
                   exclude=drive_owned)  # fmt: skip
        print("\n".join(rep.lines()))
        if not args.no_queue and not args.dry_run:
            for line in apply_modal_state(drive.base, REPO):
                print(line)
            if not args.no_fill_copies:
                done = fill_pending_copies(drive.base, REPO)
                print(f"pending-copy jobs filled: {len(done)}")
            runnable, waiting = pending_copies(drive.base)
            print(f"pending-copy: {len(runnable)} runnable, {len(waiting)} waiting on Colab")
    else:
        rep = sync(drive, modal, only, skip, push_owned=False, dry_run=args.dry_run)
        print("\n".join(rep.lines()))
    return 0 if rep.ok else 1


def pull_main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Copy a run's results into ./results/<run>/.")
    p.add_argument("--run", required=True)
    p.add_argument("--from", dest="source", choices=["drive", "modal"], default="drive")
    p.add_argument("--drive-root", default=None, help="the Drive mirror (for --from drive)")
    _modal_args(p)
    p.add_argument("--dest", type=Path, default=REPO / "results")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.source == "drive":
        src = LocalStore(resolve_root(args.drive_root), "drive")
    else:
        src = _modal_store(args, fetch_with="get")
    dst = LocalStore(args.dest / args.run, f"local:{args.dest / args.run}")
    rep = sync(src, dst, run_prefixes(args.run), push_owned=False, dry_run=args.dry_run,
               exclude=is_versioned)  # fmt: skip
    print("\n".join(rep.lines()))
    return 0 if rep.ok else 1


def check_main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare the copies of the results.")
    p.add_argument("--modal", action="store_true", help="include the Modal Volume")
    _modal_args(p)
    p.add_argument("--drive", default=None, help="the Drive root (mount or mirror)")
    p.add_argument("--local", type=Path, default=None, help="default: results/<run> with --run")
    p.add_argument("--run", default=None, help="compare only this run's folders")
    p.add_argument("--no-hash", action="store_true", help="sizes and manifests only")
    args = p.parse_args(argv)
    only = run_prefixes(args.run) if args.run else None
    hashes = "none" if args.no_hash else "all"
    invs = {}
    if args.modal:
        invs["modal"] = _modal_store(args).inventory(only, hashes)
    if args.drive:
        invs["drive"] = LocalStore(resolve_root(args.drive)).inventory(only, hashes)
    local = args.local or (REPO / "results" / args.run if args.run else None)
    if local is not None:
        invs["local"] = LocalStore(local).inventory(only, hashes)
    if len(invs) < 2:
        raise SystemExit("give at least two of --modal, --drive, --local/--run")
    c = compare(invs)
    print("\n".join(c.lines))
    return 1 if c.differences else 0


def snapshot_main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Zip a run folder with checksums into backups/.")
    p.add_argument("--run", default=None, help="zip results/<run>")
    p.add_argument("--folder", type=Path, default=None, help="or any folder (with --name)")
    p.add_argument("--name", default=None)
    p.add_argument("--out", type=Path, default=REPO / "backups")
    p.add_argument("--force", action="store_true")
    p.add_argument("--verify", type=Path, default=None, help="check an existing snapshot")
    args = p.parse_args(argv)
    if args.verify:
        problems = verify_snapshot(args.verify)
        print("\n".join(problems) or f"{args.verify}: every file matches its checksum")
        return 1 if problems else 0
    folder = args.folder or (REPO / "results" / args.run if args.run else None)
    name = args.name or args.run or (folder.name if folder else None)
    if folder is None or name is None:
        raise SystemExit("give --run, or --folder and --name")
    zip_path, sha = snapshot(folder, args.out, name, args.force)
    print(f"wrote {zip_path} ({zip_path.stat().st_size / 2**20:.1f} MiB) and {sha.name}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(sync_main())
