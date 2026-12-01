from pathlib import Path

import pytest

from homog.generate.hf_cache import purge_model_revision
from homog.generate.usage import (
    ComputeRates,
    DeviceInfo,
    UsageLog,
    estimate_units,
    load_compute_rates,
    read_usage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_compute_rates_match_gpu_names() -> None:
    rates = load_compute_rates(REPO_ROOT / "configs" / "compute.yaml")
    assert rates.units_per_hour("NVIDIA L4") == 1.71
    assert rates.units_per_hour("NVIDIA A100-SXM4-40GB") == 5.4
    assert rates.units_per_hour("NVIDIA A100-SXM4-80GB") == 7.5
    assert rates.units_per_hour("NVIDIA L40S") is None  # no guessing for other GPUs
    assert rates.units_per_hour(None) is None
    assert estimate_units(1800, 5.4) == pytest.approx(2.7)
    assert estimate_units(1800, None) is None


def test_usage_log_appends_lines(tmp_path: Path) -> None:
    rates = ComputeRates.model_validate(
        {"source": "test", "gpus": [{"pattern": "L4", "units_per_hour": 2.0}]}
    )
    log = UsageLog(tmp_path / "u.jsonl", DeviceInfo("NVIDIA L4", 1, "h"), rates)
    log.log("shard", 3600.0, output_tokens=5)
    log.log("model", 1800.0, status="ok")
    rows = read_usage(tmp_path / "u.jsonl")
    assert [r["event"] for r in rows] == ["shard", "model"]
    assert rows[0]["est_units"] == pytest.approx(2.0) and rows[0]["output_tokens"] == 5
    assert UsageLog(tmp_path / "v.jsonl", DeviceInfo(None, None, "h"), rates).units_per_hour is None


def _fake_cache(root: Path, repo: str, revisions: dict[str, dict[str, bytes]]) -> None:
    """A minimal HF hub cache: blobs, refs and snapshot symlinks, as huggingface_hub lays out."""
    import hashlib

    repo_dir = root / f"models--{repo.replace('/', '--')}"
    (repo_dir / "blobs").mkdir(parents=True)
    (repo_dir / "refs").mkdir()
    for sha, files in revisions.items():
        snap = repo_dir / "snapshots" / sha
        snap.mkdir(parents=True)
        for name, data in files.items():
            blob = repo_dir / "blobs" / hashlib.sha256(data).hexdigest()
            blob.write_bytes(data)
            (snap / name).symlink_to(Path("../..") / "blobs" / blob.name)


def test_purge_deletes_only_the_finished_revision(tmp_path: Path) -> None:
    a, b = "a" * 40, "b" * 40
    shared = b"shared tokenizer"
    _fake_cache(
        tmp_path,
        "org/model",
        {
            a: {"w.bin": b"weights A" * 100, "tok.json": shared},
            b: {"w.bin": b"B", "tok.json": shared},
        },
    )
    _fake_cache(tmp_path, "org/other", {"c" * 40: {"w.bin": b"other"}})
    freed = purge_model_revision("org/model", a, tmp_path)
    assert freed == len(b"weights A" * 100)  # the shared blob stays for revision b
    assert not (tmp_path / "models--org--model" / "snapshots" / a).exists()
    assert (tmp_path / "models--org--model" / "snapshots" / b / "tok.json").read_bytes() == shared
    assert purge_model_revision("org/model", a, tmp_path) == 0  # already gone
    assert purge_model_revision("org/model", b, tmp_path) > 0
    assert not (tmp_path / "models--org--model").exists()  # last revision: repo folder goes
    assert (tmp_path / "models--org--other").exists()
    assert purge_model_revision("org/model", a, tmp_path / "missing") == 0
