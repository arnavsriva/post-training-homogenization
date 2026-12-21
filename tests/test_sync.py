"""Results in three copies (D-076): the sync engine, the Volume's never-overwrite rule, the copy
check, snapshots, the Modal CLI calls and the Drive queue steps. Offline: the Volume is a local
folder that refuses to overwrite, like `modal volume put` without --force."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from homog.jobs.queue import Job, JobQueue
from homog.modal_share.ledger import admitted_path, call_path, rejected_path, write_once
from homog.sync import drive as drive_mod
from homog.sync.copies import compare
from homog.sync.engine import sync, verify_tree
from homog.sync.inventory import scan
from homog.sync.snapshot import snapshot, verify_snapshot
from homog.sync.stores import LocalStore, ModalStore

UNIT = "core/m@abc/humanevalplus/native"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_unit(root: Path, rel: str = UNIT, shards: range = range(3), fp: str = "fp1",
              tamper: bool = False) -> None:  # fmt: skip
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    entries = {}
    for k in shards:
        data = f"rows of {rel} shard {k}\n".encode()
        (d / f"shard_{k:04d}.jsonl").write_bytes(data)
        npz = f"npz {k}".encode()
        (d / f"shard_{k:04d}.npz").write_bytes(npz)
        entries[f"{k:04d}"] = {"prompt_ids": [f"p{k}"], "n_records": 16, "completed_at": "t",
                               "jsonl": {"size": len(data),
                                         "sha256": "0" * 64 if tamper else _sha(data)},
                               "npz": {"size": len(npz), "sha256": _sha(npz)}}  # fmt: skip
    doc = {"version": 1, "fingerprint": {"fp": fp}, "fingerprint_hash": fp, "shards": entries}
    (d / "manifest.json").write_text(json.dumps(doc))
    (d.parent / "inputs.jsonl").write_text('{"prompt_id": "p0"}\n')


class VolumeLike(LocalStore):
    """A store that never replaces a file, as the Modal Volume through `modal volume put`."""

    def __init__(self, base: Path) -> None:
        super().__init__(base, "volume")
        self.replaces = False

    def put(self, staging: Path, rels) -> None:
        for rel in rels:
            if (self.base / rel).exists():
                raise FileExistsError(rel)
        super().put(staging, rels)


def test_local_sync_copies_verifies_and_is_idempotent(tmp_path):
    src, dst = tmp_path / "modal", tmp_path / "drive"
    make_unit(src)
    make_unit(src, "verdicts/" + UNIT, range(2))
    (src / "embeddings").mkdir()
    (src / "embeddings" / "cache.npy").write_bytes(b"x")  # never synced
    (src / "core" / ".x.jsonl.tmp-1-ab").write_bytes(b"torn")  # never synced
    rep = sync(LocalStore(src), LocalStore(dst))
    assert rep.ok and rep.units_new == 2 and rep.shards_copied == 10
    assert not (dst / "embeddings").exists() and not (dst / "core" / ".x.jsonl.tmp-1-ab").exists()
    inv = scan(dst, hashes="all")
    assert not verify_tree(inv) and len(inv.manifests[UNIT]["shards"]) == 3
    assert (dst / "core/m@abc/humanevalplus/inputs.jsonl").exists()
    again = sync(LocalStore(src), LocalStore(dst))
    assert again.shards_copied == 0 and again.files_copied == 0 and not again.manifests_written


def test_sync_extends_a_unit_and_merges_its_manifest(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_unit(src, shards=range(4))
    make_unit(dst, shards=range(2))
    rep = sync(LocalStore(src), LocalStore(dst))
    assert rep.units_extended == 1 and rep.shards_copied == 4  # shards 2 and 3, two files each
    assert sorted(scan(dst).manifests[UNIT]["shards"]) == ["0000", "0001", "0002", "0003"]


def test_the_volume_is_never_overwritten(tmp_path):
    drive, vol = tmp_path / "drive", tmp_path / "vol"
    make_unit(drive, shards=range(2))
    first = sync(LocalStore(drive), VolumeLike(vol), push_owned=False)
    assert first.ok and (vol / UNIT / "manifest.json").exists()
    before = (vol / UNIT / "manifest.json").read_bytes()
    make_unit(drive, shards=range(3))  # Colab added a shard
    (drive / "checks").mkdir()
    (drive / "checks" / "r.json").write_text('{"ok": true}')
    sync(LocalStore(drive), VolumeLike(vol), push_owned=False)
    (drive / "checks" / "r.json").write_text('{"ok": false, "rerun": 1}')  # a re-check
    rep = sync(LocalStore(drive), VolumeLike(vol), push_owned=False)
    assert (vol / UNIT / "manifest.json").read_bytes() == before  # untouched
    extra = sorted(p.name for p in (vol / UNIT).glob("manifest.*.json"))
    assert len(extra) == 1 and extra[0].startswith("manifest.sync-")
    assert sorted(scan(vol).manifests[UNIT]["shards"]) == ["0000", "0001", "0002"]  # merged
    assert rep.versioned and (vol / rep.versioned[0]).exists()  # the re-check, renamed
    assert json.loads((vol / "checks" / "r.json").read_text()) == {"ok": True}
    # Modal-owned files never go up
    (drive / "modal").mkdir()
    (drive / "modal" / "launch.json").write_text("{}")
    sync(LocalStore(drive), VolumeLike(vol), push_owned=False)
    assert not (vol / "modal").exists()


def test_fingerprint_conflicts_and_bad_checksums_are_reported_not_copied(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_unit(src, fp="fp1")
    make_unit(dst, fp="fp2", shards=range(1))
    rep = sync(LocalStore(src), LocalStore(dst))
    assert not rep.ok and "different fingerprint" in rep.conflicts[0]
    bad = tmp_path / "bad"
    make_unit(bad, tamper=True)
    rep = sync(LocalStore(bad), LocalStore(tmp_path / "dst2"))
    assert rep.bad and not (tmp_path / "dst2" / UNIT / "manifest.json").exists()


def test_check_copies_finds_missing_and_different_shards(tmp_path):
    a, b, c = tmp_path / "modal", tmp_path / "drive", tmp_path / "local"
    make_unit(a)
    sync(LocalStore(a), LocalStore(b))
    sync(LocalStore(a), LocalStore(c))
    invs = {n: scan(p, hashes="all") for n, p in (("modal", a), ("drive", b), ("local", c))}
    assert compare(invs).differences == 0
    (c / UNIT / "shard_0001.jsonl").write_bytes(
        b"X" * (c / UNIT / "shard_0001.jsonl").stat().st_size
    )
    (b / UNIT / "shard_0002.npz").unlink()
    invs = {n: scan(p, hashes="all") for n, p in (("modal", a), ("drive", b), ("local", c))}
    out = compare(invs)
    text = "\n".join(out.lines)
    assert out.differences >= 3
    assert "sha256 differs from its manifest" in text and "DIFFERENT" in text
    assert "listed, missing" in text


def test_snapshot_zips_with_checksums_and_never_overwrites(tmp_path):
    run = tmp_path / "results" / "core"
    make_unit(run)
    z1, s1 = snapshot(run, tmp_path / "backups", "core")
    z2, _ = snapshot(run, tmp_path / "backups", "core")
    assert z1 != z2 and z2.stem.endswith("-2") and s1.read_text().split()[1] == z1.name
    assert verify_snapshot(z1) == []
    make_unit(tmp_path / "bad", tamper=True)
    with pytest.raises(SystemExit, match="disagree"):
        snapshot(tmp_path / "bad", tmp_path / "backups", "bad")


def test_modal_store_drives_the_cli_without_force(tmp_path):
    calls: list[list[str]] = []
    src = tmp_path / "src"
    make_unit(src, shards=range(1))
    inv_json = scan(src).to_json()

    def run(cmd):
        calls.append(list(cmd))
        if "::inventory" in cmd[3]:
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(inv_json))
        elif "::pack" in cmd[3]:
            rels = Path(cmd[cmd.index("--list-file") + 1]).read_text().split()
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tf:
                for rel in rels:
                    tf.add(src / rel, arcname=rel)
            Path(cmd[cmd.index("--out") + 1]).write_bytes(buf.getvalue())

    store = ModalStore("homog-outputs", Path("modal_app.py"), "modal_test", "modal", run=run)
    inv = store.inventory(["core"], "none")
    assert calls[0][:4] == ["modal", "run", "-q", "modal_app.py::inventory"]
    assert calls[0][calls[0].index("--prefix") + 1] == "modal_test"
    assert set(inv.manifests) == {UNIT}
    rep = sync(store, LocalStore(tmp_path / "drive"))
    assert rep.ok and rep.shards_copied == 2
    staging = tmp_path / "stage"
    (staging / "a").mkdir(parents=True)
    (staging / "a" / "f.txt").write_text("x")
    store.put(staging, ["a/f.txt"])
    put = calls[-1]
    assert put[:4] == ["modal", "volume", "put", "homog-outputs"] and "--force" not in put
    assert put[-1] == "/modal_test/a"


def test_drive_queue_marks_modal_jobs_done_and_moves_handed_over_ones(tmp_path, monkeypatch):
    def job(i: int) -> Job:
        return Job(id=f"core/generate/tulu3_8b/s{i}", kind="generate",
                   experiment="configs/experiments/main.yaml", model="tulu3_8b/sft",
                   resource="gpu", platform="modal", large_model=True)  # fmt: skip

    root = tmp_path
    q = JobQueue(root / "queue")
    copy = Job(id="decoding_sweep/generate/x@native", kind="generate", reuse_only=True,
               experiment="configs/experiments/decoding_sweep.yaml", model="olmo3_7b_instruct/sft",
               resource="cpu", after=("core/generate/olmo/sft@native",))  # fmt: skip
    q.seed([job(0), job(1), copy])
    for i in (0, 1):
        write_once(admitted_path(root, job(i).id), {"job_id": job(i).id, "allowance_usd": 5})
    p = call_path(root, job(0).id, "s")
    p.parent.mkdir(parents=True)
    rec = {
        "job_id": job(0).id,
        "status": "done",
        "cost_usd": 2.5,
        "gpu_s": 900,
        "gpu_name": "NVIDIA H100 80GB HBM3",
        "started": "1",
        "heartbeat": "2026-12-21T00:00:00+00:00",
    }
    p.write_text(json.dumps(rec))
    write_once(rejected_path(root, job(1).id), {"job_id": job(1).id, "reason": "spend cap",
                                                 "time": "2026-12-21T00:00:00+00:00"})  # fmt: skip
    monkeypatch.setattr(drive_mod, "job_gaps", lambda j, r, repo: [])
    lines = drive_mod.apply_modal_state(root, Path("."))
    state = q.load()
    assert job(0).id in state.done_ids()
    moved = next(e for e in state.todo if e.id == job(1).id)
    assert moved.platform == "colab" and "spend cap" in (moved.moved or "")
    assert any("done (Modal" in x for x in lines) and any("moved to the Colab" in x for x in lines)
    runnable, waiting = drive_mod.pending_copies(root)
    assert runnable == [] and waiting == [copy.id]
