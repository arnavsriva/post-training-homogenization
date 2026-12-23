"""D-080: the name-tolerant sensitivity for renamed MBPP+ functions (Q-017)."""

from __future__ import annotations

from pathlib import Path

from homog.analysis.name_tolerance import tolerant_counts, tolerant_difference
from homog.analysis.verdict_summary import load_verdicts
from homog.generate.shards import read_jsonl
from homog.models.registry import load_dataset_registry
from homog.sync.inventory import run_prefixes
from homog.verify.cli import build_parser
from homog.verify.code_extract import entry_point_variant, rename_entry_point
from homog.verify.code_verifier import CodeVerifier
from homog.verify.config import CodeSettings, PassAtKSettings
from homog.verify.stage import VERDICTS_DIR, Verifier, VerifyOptions, verify_run
from verify_fixtures import MBPP_CODE, fake_loader, gen_record, mbpp_prompt, write_generation_unit

REPO = Path(__file__).resolve().parents[1]
DATASETS = load_dataset_registry(REPO / "configs" / "datasets.yaml")
FAST = CodeSettings(timeout_factor=4.0, min_timeout_s=2.0, max_timeout_s=10.0, memory_mb=1024)
MODEL = "o__m@aaaaaaaaaaaa"


def _fenced(code: str) -> str:
    return "```python\n" + code + "```\n"


def test_a_variant_matches_up_to_case_and_underscores_only() -> None:
    text = "def differ_at_one_bit_pos(a, b):\n    return differ_at_one_bit_pos(b, a)\n"
    assert entry_point_variant(text, "differ_At_One_Bit_Pos") == "differ_at_one_bit_pos"
    assert entry_point_variant(text, "differ_at_one_bit_pos") is None  # exact: not a variant
    assert entry_point_variant(text, "differ_bits") is None  # another name: not a variant
    renamed = rename_entry_point(text, "differ_at_one_bit_pos", "differ_At_One_Bit_Pos")
    assert renamed.count("differ_At_One_Bit_Pos") == 2  # definition and recursive call
    assert rename_entry_point("x_y = 1\ndef x(): pass\n", "x", "X") == "x_y = 1\ndef X(): pass\n"


def _make(kind: str) -> Verifier:
    return CodeVerifier(FAST, lambda p: p.text, workers=2)


def test_the_sensitivity_regrades_renamed_functions_apart(tmp_path: Path) -> None:
    prompt = mbpp_prompt()  # entry point similar_elements
    renamed = MBPP_CODE.replace("similar_elements", "Similar_Elements")
    other = MBPP_CODE.replace("similar_elements", "shared")
    recs = [
        gen_record("mbppplus", prompt.id, _fenced(MBPP_CODE), 0),  # exact name: passes
        gen_record("mbppplus", prompt.id, _fenced(renamed), 1),  # renamed by case
        gen_record("mbppplus", prompt.id, _fenced(other), 2),  # another name: stays a fail
        gen_record("mbppplus", prompt.id, _fenced(renamed), 3, finish_reason="length"),
    ]
    write_generation_unit(tmp_path, "exp", MODEL, "mbppplus", "native", [recs])
    load = fake_loader([prompt])
    verify_run(tmp_path, "exp", DATASETS, load, _make, VerifyOptions())
    primary = read_jsonl(tmp_path / VERDICTS_DIR / f"exp/{MODEL}/mbppplus/native/shard_0000.jsonl")
    outcomes = ["pass", "missing_entry_point", "missing_entry_point", "truncated_no_answer"]
    assert [v["outcome"] for v in primary] == outcomes
    assert primary[3]["error"].startswith("missing_entry_point")  # D-045 keeps the reason

    (r,) = verify_run(tmp_path, "exp", DATASETS, load, _make, VerifyOptions(), name_tolerant=True)
    assert (r.n_new, r.n_verdicts) == (1, 2)
    unit = tmp_path / VERDICTS_DIR / f"exp_name_tolerant/{MODEL}/mbppplus/native"
    rows = read_jsonl(unit / "shard_0000.jsonl")
    assert [v["sample_idx"] for v in rows] == [1, 3]  # the truncated one had a complete block
    assert rows[0]["outcome"] == "pass" and rows[0]["name_variant"] == "Similar_Elements"
    assert rows[0]["primary_outcome"] == "missing_entry_point"
    again = read_jsonl(tmp_path / VERDICTS_DIR / f"exp/{MODEL}/mbppplus/native/shard_0000.jsonl")
    assert again == primary  # the primary verdicts are untouched
    (r,) = verify_run(tmp_path, "exp", DATASETS, load, _make, VerifyOptions(), name_tolerant=True)
    assert r.n_new == 0  # a rerun is a no-op

    verdicts = load_verdicts(tmp_path / VERDICTS_DIR / "exp")
    tolerant = load_verdicts(tmp_path / VERDICTS_DIR / "exp_name_tolerant")
    counts = tolerant_counts(verdicts, tolerant).iloc[0]
    assert counts[["missing_entry_point", "renamed", "renamed_pass"]].tolist() == [3, 2, 2]
    diff = tolerant_difference(verdicts, tolerant, PassAtKSettings(n_bootstrap=100), [1]).iloc[0]
    assert diff["name_tolerant"] - diff["primary"] == diff["difference"]
    assert (diff["primary"], diff["name_tolerant"]) == (0.25, 0.75)


def test_the_cli_flag_and_the_synced_folder() -> None:
    assert build_parser().parse_args(["--config", "x.yaml", "--name-tolerant"]).name_tolerant
    assert "verdicts/core_name_tolerant" in run_prefixes("core")
