from dataclasses import dataclass

import pytest

from homog.models.hub import (
    RepoReport,
    filter_step_branches,
    format_gb,
    step_number,
    weight_bytes,
    weights_fingerprint,
)
from homog.models.hub_report import CheckpointSeriesReport, HubReport, render_markdown


@dataclass
class Lfs:
    sha256: str


@dataclass
class Sib:
    rfilename: str
    size: int | None
    lfs: Lfs | None = None


def test_step_branches_sorted_numerically_with_mixed_padding() -> None:
    branches = ["main", "step_1000", "step_050", "step_0800", "step_100", "dev"]
    assert filter_step_branches(branches, r"^step_?\d+$") == [
        "step_050",
        "step_100",
        "step_0800",
        "step_1000",
    ]


def test_step_number_rejects_names_without_digits() -> None:
    assert step_number("step_0450") == 450
    with pytest.raises(ValueError):
        step_number("main")


def test_weight_bytes_prefers_safetensors() -> None:
    files = [Sib("a.safetensors", 10), Sib("b.safetensors", 5), Sib("pytorch_model.bin", 99)]
    assert weight_bytes(files) == 15
    assert weight_bytes([Sib("pytorch_model.bin", 99), Sib("README.md", 1)]) == 99
    assert weight_bytes([Sib("README.md", 1)]) is None
    assert weight_bytes([Sib("a.safetensors", None)]) is None


def test_weights_fingerprint_tracks_weight_hashes_only() -> None:
    a = [Sib("m.safetensors", 1, Lfs("aa")), Sib("README.md", 1)]
    b = [Sib("m.safetensors", 1, Lfs("aa")), Sib("README.md", 2)]
    c = [Sib("m.safetensors", 1, Lfs("bb"))]
    assert weights_fingerprint(a) == weights_fingerprint(b)
    assert weights_fingerprint(a) != weights_fingerprint(c)
    assert weights_fingerprint([Sib("m.safetensors", 1, None)]) is None


def test_format_gb() -> None:
    assert format_gb(14_600_000_000) == "14.60"
    assert format_gb(None) == "?"


def _report(**kw: object) -> RepoReport:
    base: dict[str, object] = {
        "repo_id": "org/m",
        "repo_type": "model",
        "revision": "main",
        "required": True,
    }
    base.update(kw)
    return RepoReport(**base)  # type: ignore[arg-type]


def test_render_flags_required_failures_and_main_match() -> None:
    series = CheckpointSeriesReport(
        lineage="l",
        model_id="org/m",
        branch_pattern=r"^step_\d+$",
        all_branches=["main", "step_1"],
        checkpoints=[_report(revision="step_1", weights_fingerprint="f1")],
        main_matches="step_1",
        main_fingerprint="f1",
    )
    report = HubReport(
        generated_at="2026-01-01 00:00 UTC",
        hub_library_version="x",
        token_present=False,
        models=[_report(roles=["l/base"]), _report(repo_id="org/gone", status="missing")],
        checkpoint_series=[series],
        datasets=[],
        discovery=[],
    )
    md = render_markdown(report)
    assert "yes, `step_1`" in md
    assert "NOT usable: `org/gone` (missing)" in md
    assert [r.repo_id for r in report.failures()] == ["org/gone"]
