"""D-078 (the author's Q-015 decision): a truncated sample of a reasoning format that was cut off
before its reasoning ended fails, even with a complete answer earlier in the reasoning; the
lenient sensitivity grades it on the last complete answer in the cut-off text."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from homog.analysis.reasoning_cutoff import affected_counts, lenient_difference
from homog.analysis.verdict_summary import load_verdicts
from homog.generate.shards import MANIFEST, read_jsonl
from homog.models.registry import load_dataset_registry
from homog.verify.code_verifier import CodeVerifier
from homog.verify.config import CodeSettings, MathSettings, PassAtKSettings
from homog.verify.math_verifier import MathVerifier
from homog.verify.stage import VERDICTS_DIR, Verifier, VerifyOptions, verify_run
from homog.verify.truncation import first_code_fence, graded_record
from verify_fixtures import (
    HE_SOLUTION,
    fake_loader,
    gen_record,
    humaneval_prompt,
    math_prompt,
    write_generation_unit,
)

REPO = Path(__file__).resolve().parents[1]
DATASETS = load_dataset_registry(REPO / "configs" / "datasets.yaml")
FAST = CodeSettings(timeout_factor=4.0, min_timeout_s=2.0, max_timeout_s=10.0, memory_mb=1024)
FUNC = "def has_close_elements(numbers, threshold):\n" + HE_SOLUTION
FENCED = "```python\n" + FUNC + "```\n"
DRAFT_IN_PROSE = "Let me write it:\n\n" + FUNC + "\nWait, let me test it on the examples. First,"


def _rec(
    task: str,
    text: str,
    fmt: str = "raw_chat",
    finish: str = "length",
    opened: bool = False,
    pid: str = "HumanEval/0",
    idx: int = 0,
) -> dict[str, Any]:
    r = gen_record(task, pid, text, idx, prompt_format=fmt, finish_reason=finish)
    return {**r, "reasoning_close": "</think>", "reasoning_open": opened}


def test_undelimited_code_cut_in_its_prose_reasoning_has_no_answer() -> None:
    g = graded_record(_rec("humanevalplus", DRAFT_IN_PROSE))
    assert (g["cut_in_reasoning"], g["text"], g["truncated"]) == (True, "", True)
    lenient = graded_record(_rec("humanevalplus", DRAFT_IN_PROSE), lenient=True)
    assert lenient["text"] == DRAFT_IN_PROSE
    assert lenient["answer_rule"] == "whole_text_last_answer"
    # finished samples are untouched: the whole text, as before
    done = graded_record(_rec("humanevalplus", DRAFT_IN_PROSE, finish="stop"))
    assert (done["cut_in_reasoning"], done["text"]) == (False, DRAFT_IN_PROSE)


def test_undelimited_code_reaches_its_answer_at_the_first_fence() -> None:
    text = DRAFT_IN_PROSE + " fine.```python\n" + FUNC + "```\n\nThe function compares each"
    g = graded_record(_rec("humanevalplus", text))
    assert not g["cut_in_reasoning"]
    assert g["text"].startswith("```python\n") and "Let me write it" not in g["text"]
    # D-077's model too: its template opened a block, but it reasons undelimited
    ruled = graded_record(
        _rec("humanevalplus", text, opened=True), answer_rule="whole_text_last_answer"
    )
    assert (ruled["cut_in_reasoning"], ruled["text"]) == (False, g["text"])
    cut = graded_record(
        _rec("humanevalplus", DRAFT_IN_PROSE, opened=True), answer_rule="whole_text_last_answer"
    )
    assert cut["cut_in_reasoning"]
    # another language's block does not end the reasoning; an opened answer block does
    assert first_code_fence("x\n```text\nout\n```\nmore\n```python\ny\n") == 23
    assert first_code_fence("prose only\n") is None


def test_a_block_the_input_opened_ends_only_at_its_close_tag() -> None:
    # Think-SFT (reasoning_chat): cut inside the block -> no answer, even with a fenced block
    inside = "Okay.\n" + FENCED + "Hmm, but what about"
    g = graded_record(_rec("humanevalplus", inside, fmt="reasoning_chat", opened=True))
    assert (g["cut_in_reasoning"], g["text"]) == (True, "")
    after = "Okay.</think>\n" + FENCED + "This works because"
    g = graded_record(_rec("humanevalplus", after, fmt="reasoning_chat", opened=True))
    assert (g["cut_in_reasoning"], g["text"]) == (False, "\n" + FENCED + "This works because")


def test_undelimited_math_cut_off_never_reached_its_last_line_answer() -> None:
    text = "So x = 1/2, i.e. \\boxed{\\frac{1}{2}}.\n\nWait, let me double-check by"
    g = graded_record(_rec("math500", text, pid="test/algebra/1.json"))
    assert (g["cut_in_reasoning"], g["text"]) == (True, "")
    assert (
        graded_record(_rec("math500", text, pid="test/algebra/1.json"), lenient=True)["text"]
        == text
    )
    done = graded_record(_rec("math500", text, finish="stop", pid="test/algebra/1.json"))
    assert not done["cut_in_reasoning"] and done["text"] == text


def test_formats_without_a_reasoning_section_are_unchanged() -> None:
    for fmt in ("chat", "base_fewshot"):
        r = _rec("humanevalplus", DRAFT_IN_PROSE, fmt=fmt)
        g = graded_record(r)
        assert not g["cut_in_reasoning"] and g["text"] == DRAFT_IN_PROSE


def _make(kind: str) -> Verifier:
    if kind == "code":
        return CodeVerifier(FAST, lambda p: p.text, workers=2)
    return MathVerifier(MathSettings(), workers=0)


def test_the_stage_fails_cut_samples_and_records_their_lenient_grade(tmp_path: Path) -> None:
    he, mp = humaneval_prompt(), math_prompt()
    code = [
        _rec("humanevalplus", DRAFT_IN_PROSE, idx=0),  # cut in reasoning; lenient passes
        _rec("humanevalplus", "Plan.```python\n" + FUNC + "```\nIt", idx=1),  # reached its answer
        _rec("humanevalplus", FENCED, finish="stop", idx=2),  # finished
        _rec("humanevalplus", "Hmm, let me think about", idx=3),  # cut, nothing in it
    ]
    math = [
        _rec("math500", "\\boxed{\\frac{1}{2}} Wait, but", pid=mp.id, idx=0),
        _rec("math500", "Answer: \\boxed{\\frac{1}{2}}", finish="stop", pid=mp.id, idx=1),
    ]
    fp = {"prompt_format": "raw_chat"}
    write_generation_unit(
        tmp_path, "exp", "o__m@aaaaaaaaaaaa", "humanevalplus", "native", [code], fp
    )
    write_generation_unit(tmp_path, "exp", "o__m@aaaaaaaaaaaa", "math500", "native", [math], fp)
    verify_run(tmp_path, "exp", DATASETS, fake_loader([he, mp]), _make, VerifyOptions())
    unit = tmp_path / VERDICTS_DIR / "exp/o__m@aaaaaaaaaaaa/humanevalplus/native"
    rows = read_jsonl(unit / "shard_0000.jsonl")
    got = [(v["outcome"], v["cut_in_reasoning"], v["lenient_outcome"]) for v in rows]
    assert got == [
        ("truncated_no_answer", True, "pass"),
        ("pass", False, None),
        ("pass", False, None),
        ("truncated_no_answer", True, "truncated_no_answer"),
    ]
    grading = json.loads((unit / MANIFEST).read_text())["fingerprint"]["grading"]
    assert grading["reasoning_cutoff"] == "reasoning-cutoff-1"
    verdicts = load_verdicts(tmp_path / VERDICTS_DIR / "exp")
    counts = affected_counts(verdicts).set_index("task")
    assert counts.loc["humanevalplus-test", ["cut_in_reasoning", "answer_in_reasoning",
                                             "lenient_pass"]].tolist() == [2, 1, 1]  # fmt: skip
    assert counts.loc["math500-test", ["cut_in_reasoning", "lenient_pass"]].tolist() == [1, 1]
    diff = lenient_difference(verdicts, PassAtKSettings(n_bootstrap=200), [1]).set_index("task")
    assert diff.loc["humanevalplus-test", "primary"] == 0.5
    assert diff.loc["humanevalplus-test", "lenient"] == 0.75
    assert diff.loc["math500-test", "difference"] == 0.5


def test_chat_units_keep_their_fingerprint(tmp_path: Path) -> None:
    he = humaneval_prompt()
    rec = gen_record("humanevalplus", he.id, FUNC)
    write_generation_unit(tmp_path, "exp", "o__m@aaaaaaaaaaaa", "humanevalplus", "native", [[rec]],
                          {"prompt_format": "chat"})  # fmt: skip
    verify_run(tmp_path, "exp", DATASETS, fake_loader([he]), _make, VerifyOptions())
    unit = tmp_path / VERDICTS_DIR / "exp/o__m@aaaaaaaaaaaa/humanevalplus/native"
    grading = json.loads((unit / MANIFEST).read_text())["fingerprint"]["grading"]
    assert "reasoning_cutoff" not in grading
