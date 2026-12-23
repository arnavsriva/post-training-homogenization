"""The verification stage: verdict shards mirror generation shards and resume like them
(D-043). Offline: fake generation runs on disk, hand-written prompts, the real sandbox."""

import json
import sys
from pathlib import Path

import pytest

from homog.analysis.verdict_summary import load_verdicts, passk_table, verdict_counts
from homog.generate.shards import MANIFEST, FingerprintMismatchError, read_jsonl
from homog.generate.usage import USAGE_FILE, read_usage
from homog.models.registry import load_dataset_registry
from homog.verify.cli import main as verify_main
from homog.verify.code_verifier import CodeVerifier
from homog.verify.config import CodeSettings, MathSettings, PassAtKSettings
from homog.verify.math_verifier import MathVerifier
from homog.verify.records import VOLATILE_VERDICT_FIELDS
from homog.verify.stage import VERDICTS_DIR, Verifier, VerifyOptions, verify_run
from shard_compare import assert_same_and_complete, run_and_kill
from verify_fixtures import (
    code_run,
    fake_loader,
    gen_record,
    math_prompt,
    write_generation_unit,
)

REPO = Path(__file__).resolve().parents[1]
DATASETS = load_dataset_registry(REPO / "configs" / "datasets.yaml")
FAST = CodeSettings(timeout_factor=4.0, min_timeout_s=2.0, max_timeout_s=10.0, memory_mb=1024)
UNIT = "exp/org__model@aaaaaaaaaaaa/humanevalplus/native"


def _make(settings: CodeSettings = FAST):
    def make(kind: str) -> Verifier:
        if kind == "code":
            return CodeVerifier(settings, lambda p: p.text, workers=4)
        return MathVerifier(MathSettings(), workers=0)

    return make


def _run(root: Path, prompts, opts: VerifyOptions | None = None, settings=FAST):
    opts = opts or VerifyOptions()
    return verify_run(root, "exp", DATASETS, fake_loader(prompts), _make(settings), opts)


def test_verdict_shards_mirror_generation_shards_and_rerun_is_a_noop(tmp_path: Path) -> None:
    prompts = code_run(tmp_path, n_prompts=2, k=3)
    mp = math_prompt()
    write_generation_unit(
        tmp_path,
        "exp",
        "org__model@aaaaaaaaaaaa",
        "math500",
        "native",
        [[gen_record("math500", mp.id, t, i) for i, t in enumerate(["\\boxed{0.5}", "no idea"])]],
    )
    nb = [gen_record("noveltybench", "curated-0", "A story.", 0)]
    write_generation_unit(
        tmp_path, "exp", "org__model@aaaaaaaaaaaa", "noveltybench", "native", [nb]
    )
    results = _run(tmp_path, [*prompts, mp])
    assert [(r.unit, r.n_new, r.n_verdicts) for r in results] == [
        (UNIT, 2, 6),
        ("exp/org__model@aaaaaaaaaaaa/math500/native", 1, 2),
    ]  # NoveltyBench has no verifier
    vdir = tmp_path / VERDICTS_DIR / UNIT
    manifest = json.loads((vdir / MANIFEST).read_text())
    gen_manifest = json.loads((tmp_path / UNIT / MANIFEST).read_text())
    for key in ("0000", "0001"):
        assert manifest["shards"][key]["source"] == {
            "generation_jsonl_sha256": gen_manifest["shards"][key]["jsonl"]["sha256"]
        }
        assert manifest["shards"][key]["npz"] is None
    rows = read_jsonl(vdir / "shard_0000.jsonl")
    gen = read_jsonl(tmp_path / UNIT / "shard_0000.jsonl")
    assert [(v["prompt_id"], v["sample_idx"], v["generation_row"]) for v in rows] == [
        (g["prompt_id"], g["sample_idx"], i) for i, g in enumerate(gen)
    ]
    assert [v["outcome"] for v in rows] == ["pass", "wrong_answer", "no_code"]
    assert [v["status"] for v in rows] == ["pass", "fail", "extraction_failed"]
    assert manifest["fingerprint"]["verifier"]["settings"] == FAST.model_dump()
    assert (
        manifest["fingerprint"]["generation_fingerprint_hash"] == gen_manifest["fingerprint_hash"]
    )
    again = _run(tmp_path, [*prompts, mp])
    assert [r.n_new for r in again] == [0, 0]


def test_limit_then_full_run_extends_the_same_units(tmp_path: Path) -> None:
    prompts = code_run(tmp_path, n_prompts=3, k=2)
    first = _run(tmp_path, prompts, VerifyOptions(limit=1))
    assert (first[0].n_shards, first[0].n_new) == (1, 1)
    full = _run(tmp_path, prompts)
    assert (full[0].n_shards, full[0].n_new) == (3, 2)


def test_a_rewritten_generation_shard_is_verified_again(tmp_path: Path) -> None:
    prompts = code_run(tmp_path, n_prompts=2, k=2)
    _run(tmp_path, prompts)
    p = prompts[0]
    write_generation_unit(  # shard 0 regenerated (e.g. a --limit shard extended): new sha
        tmp_path,
        "exp",
        "org__model@aaaaaaaaaaaa",
        "humanevalplus",
        "native",
        [[gen_record("humanevalplus", p.id, "?", s) for s in range(2)]],
    )
    redo = _run(tmp_path, prompts)
    assert redo[0].n_new == 1
    rows = read_jsonl(tmp_path / VERDICTS_DIR / UNIT / "shard_0000.jsonl")
    assert [v["outcome"] for v in rows] == ["no_code", "no_code"]


def test_other_settings_are_refused_unless_recomputed(tmp_path: Path) -> None:
    prompts = code_run(tmp_path, n_prompts=1, k=1)
    _run(tmp_path, prompts)
    other = CodeSettings(timeout_factor=8.0, min_timeout_s=2.0, max_timeout_s=10.0, memory_mb=1024)
    with pytest.raises(FingerprintMismatchError):
        _run(tmp_path, prompts, settings=other)
    redone = _run(tmp_path, prompts, VerifyOptions(recompute=True), settings=other)
    assert redone[0].n_new == 1


def test_dry_run_writes_nothing_and_incomplete_generation_shards_are_skipped(
    tmp_path: Path,
) -> None:
    prompts = code_run(tmp_path, n_prompts=2, k=1)
    (tmp_path / UNIT / "shard_0001.jsonl").write_text("torn")  # listed, but the size is wrong
    (tmp_path / UNIT / "shard_0007.jsonl").write_text("{}\n")  # orphan: not in the manifest
    dry = _run(tmp_path, prompts, VerifyOptions(dry_run=True))
    assert (dry[0].n_shards, dry[0].n_new) == (1, 1)
    assert not (tmp_path / VERDICTS_DIR).exists()
    real = _run(tmp_path, prompts)
    assert (real[0].n_shards, real[0].n_new, real[0].n_verdicts) == (1, 1, 1)


def test_counts_and_passk_tables(tmp_path: Path) -> None:
    prompts = code_run(tmp_path, n_prompts=3, k=3)
    _run(tmp_path, prompts)
    verdicts = load_verdicts(tmp_path / VERDICTS_DIR / "exp")
    counts = verdict_counts(verdicts)
    row = counts.iloc[0]
    assert (row["samples"], row["prompts"], row["pass"], row["fail"]) == (9, 3, 3, 3)
    assert (row["extraction_failed"], row["wrong_answer"], row["no_code"]) == (3, 3, 3)
    passk = passk_table(verdicts, PassAtKSettings(n_bootstrap=200))
    assert list(passk["k"]) == [1, 2, 3]
    assert passk.iloc[0]["pass_at_k"] == pytest.approx(1 / 3)
    assert passk.iloc[2]["pass_at_k"] == pytest.approx(1.0)


def _cli_setup(tmp_path: Path, out_name: str = "out") -> tuple[list[str], Path]:
    config = tmp_path / "exp.yaml"
    config.write_text(
        "name: exp\nbackend: transformers\nseed: 1\nk: 3\ndecoders: [native]\n"
        "models:\n  - {lineage: cpu_smoke, stage: smoke}\n"
        "tasks:\n  - {task: humanevalplus}\n"
    )
    settings = tmp_path / "verify.yaml"
    settings.write_text(
        "code: {timeout_factor: 4.0, min_timeout_s: 2.0, max_timeout_s: 10.0, memory_mb: 1024}\n"
    )
    out = tmp_path / out_name
    argv = [
        "--config", str(config), "--config-dir", str(REPO / "configs"),
        "--settings", str(settings), "--output-root", str(out), "--workers", "2",
    ]  # fmt: skip
    return argv, out


def test_cli_filters_usage_log_and_table(tmp_path: Path, capsys) -> None:
    argv, out = _cli_setup(tmp_path)
    loader = fake_loader(code_run(out, n_prompts=2, k=3))
    with pytest.raises(SystemExit, match="--task"):
        verify_main([*argv, "--task", "math500"], load_prompts=loader)
    with pytest.raises(SystemExit, match="--decoding"):
        verify_main([*argv, "--decoding", "deployed"], load_prompts=loader)
    assert verify_main([*argv, "--dry-run"], load_prompts=loader) == 0
    assert f"{UNIT}: 2 pending of 2 shards" in capsys.readouterr().out
    model = ["--model", "org__model@aaaaaaaaaaaa"]
    assert verify_main([*argv, *model, "--task", "humanevalplus"], load_prompts=loader) == 0
    printed = capsys.readouterr().out
    assert f"{UNIT}: 2 new of 2 shards, 6 verdicts" in printed
    assert "wrong_answer" in printed and "no_code" in printed
    event, tolerant = read_usage(out / USAGE_FILE)  # D-080's sensitivity follows by default
    assert event["event"] == "verify" and event["verdicts"] == 6
    assert event["outcomes"] == {"pass": 2, "wrong_answer": 2, "no_code": 2}
    assert tolerant["event"] == "verify_name_tolerant" and tolerant["verdicts"] == 0
    assert (out / "verdicts" / "exp_name_tolerant").is_dir()
    with pytest.raises(SystemExit, match="exclude"):
        verify_main([*argv, "--name-tolerant", "--skip-name-tolerant"], load_prompts=loader)
    assert verify_main([*argv, *model, "--skip-name-tolerant"], load_prompts=loader) == 0
    assert [e["event"] for e in read_usage(out / USAGE_FILE)][2:] == ["verify"]


FAKE_CLI = Path(__file__).resolve().parent / "verify_fakes.py"


def test_killed_verification_resumes_to_the_uninterrupted_verdicts(tmp_path: Path) -> None:
    killed_argv, killed = _cli_setup(tmp_path, "killed")
    clean_argv, clean = _cli_setup(tmp_path, "clean")
    prompts = code_run(killed, n_prompts=8, k=3)
    code_run(clean, n_prompts=8, k=3)
    # ~0.3 s per shard (one slow passing sample each); SIGKILL once two shards are done.
    run_and_kill([sys.executable, str(FAKE_CLI), *killed_argv], killed / VERDICTS_DIR, 2, 8, 120)
    assert verify_main(killed_argv, load_prompts=fake_loader(prompts)) == 0  # resume
    assert verify_main(clean_argv, load_prompts=fake_loader(prompts)) == 0  # reference
    assert_same_and_complete(
        killed / VERDICTS_DIR,
        clean / VERDICTS_DIR,
        {UNIT: 8 * 3},
        volatile=VOLATILE_VERDICT_FIELDS,
    )
