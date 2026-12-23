"""The whole_text_last_answer grading rule (D-077): reasoning followed by a final answer, with
code drafts on the way, graded on the whole text even if the template opened a reasoning block
that was never closed."""

from __future__ import annotations

from pathlib import Path

from homog.generate.config import ModelRef
from homog.generate.plan import resolve_model
from homog.models.registry import load_model_registry
from homog.verify.cli import answer_rules
from homog.verify.code_extract import (
    extract_last_complete,
    last_complete_function,
    unglue_fences,
)
from homog.verify.code_verifier import extract_program
from homog.verify.truncation import graded_record, graded_text

REPO = Path(__file__).resolve().parents[1]
EP = "below_zero"
DRAFT = "def below_zero(ops):\n    return False\n"
FINAL = "def below_zero(ops):\n    b = 0\n    for o in ops:\n        b += o\n        if b < 0:\n            return True\n    return False\n"  # noqa: E501


def _fence(code: str, closed: bool = True) -> str:
    return "```python\n" + code + ("```\n" if closed else "")


def test_the_last_complete_valid_block_wins_over_drafts() -> None:
    text = "Okay, a first try:\n" + _fence(DRAFT) + "Wait, that is wrong.\n" + _fence(FINAL)
    r = extract_last_complete(text, EP)
    assert (r.failure, r.source, r.n_blocks, r.program) == (None, "fenced", 2, FINAL)


def test_an_unclosed_or_invalid_last_block_is_never_taken() -> None:
    cut = (
        "draft:\n" + _fence(FINAL) + "now refine:\n" + _fence("def below_zero(ops):\n    b", False)
    )
    assert extract_last_complete(cut, EP, truncated=True).program == FINAL
    broken = _fence(FINAL) + _fence("def below_zero(ops:\n    pass\n")
    assert extract_last_complete(broken, EP).program == FINAL
    only_open = "x\n" + _fence(FINAL, closed=False)
    r = extract_last_complete(only_open, EP, truncated=True)
    assert (r.program, r.failure, r.detail) == (None, "no_code", "no complete code block")


def test_the_last_block_must_define_the_entry_point() -> None:
    text = _fence(FINAL) + "Example:\n" + _fence("print(below_zero([1, -2]))\n")
    r = extract_last_complete(text, EP)
    assert (r.program, r.failure) == (None, "missing_entry_point")


def test_bare_text_takes_the_last_complete_entry_point_function() -> None:
    text = "Reasoning.\n" + DRAFT + "\nBetter:\n" + FINAL + "\nThat is the answer.\n"
    assert last_complete_function(text, EP, truncated=False) == FINAL
    r = extract_last_complete(text, EP)
    assert (r.failure, r.source, r.program) == (None, "bare", FINAL)
    # a function still being written at the budget's cutoff is a draft: the earlier one counts
    cut = "Reasoning.\n" + FINAL + "\nBetter:\ndef below_zero(ops):\n    b = 0\n    for o in ops"
    assert extract_last_complete(cut, EP, truncated=True).program == FINAL
    assert extract_last_complete("prose only", EP).failure == "no_code"


def test_the_rule_grades_past_a_reasoning_block_that_was_never_closed() -> None:
    text = "Okay.\n" + _fence(FINAL) + "So the answer is above."
    record = {
        "text": text,
        "finish_reason": "stop",
        "prompt_format": "raw_chat",
        "reasoning_close": "</think>",
        "reasoning_open": True,
        "assistant_text": "",
    }
    assert graded_text(record).text == ""  # D-064: no answer
    g = graded_record(record, answer_rule="whole_text_last_answer")
    assert g["text"] == record["text"] and g["answer_rule"] == "whole_text_last_answer"
    assert graded_record(record)["answer_rule"] is None

    class P:  # the prompt fields extract_program reads
        task, text, metadata = "humanevalplus", "", {"entry_point": EP}

    assert extract_program(P(), g, lambda p: "").program == FINAL  # type: ignore[arg-type]
    assert extract_program(P(), graded_record(record), lambda p: "").failure == "no_code"  # type: ignore[arg-type]


def test_models_yaml_sets_the_rule_and_the_cli_finds_it_by_model_directory() -> None:
    models = load_model_registry(REPO / "configs" / "models.yaml")
    rules = answer_rules(REPO / "configs" / "experiments" / "main.yaml", REPO / "configs")
    for lineage, lin in models.lineages.items():
        for st in lin.stages:
            if st.answer_rule is not None:
                spec = resolve_model(ModelRef(lineage=lineage, stage=st.stage), models)
                assert spec.answer_rule == st.answer_rule
    assert all(r == "whole_text_last_answer" for r in rules.values())
    # D-077: Olmo 3 RL-Zero Code only (and its RL checkpoints); its siblings keep D-064
    ruled = {
        (lin, st.stage) for lin, x in models.lineages.items() for st in x.stages if st.answer_rule
    }
    assert ruled == {("olmo3_7b_rlzero", "rlzero_code")}
    assert [k for k in rules if "RL-Zero" in k] == [
        k for k in rules if "Olmo-3-7B-RL-Zero-Code" in k
    ]
    assert any("Olmo-3-7B-RL-Zero-Code" in k for k in rules)


def test_metrics_read_the_text_by_the_rule_the_verdict_was_graded_under() -> None:
    from homog.metrics.stage import to_samples

    record = {
        "prompt_id": "HumanEval/3",
        "sample_idx": 0,
        "text": "Okay.\n" + _fence(FINAL) + "So the answer is above.",
        "n_tokens": 40,
        "finish_reason": "stop",
        "prompt_format": "raw_chat",
        "reasoning_close": "</think>",
        "reasoning_open": True,
        "assistant_text": "",
    }
    verdict = {"status": "pass", "verifier": "code", "extracted": FINAL, "reference_ok": True}
    key = ("HumanEval/3", 0)
    old = to_samples([record], {key: verdict}, ())["HumanEval/3"][0]
    new = to_samples([record], {key: {**verdict, "answer_rule": "whole_text_last_answer"}}, ())
    assert old.text == "" and new["HumanEval/3"][0].text == record["text"]


def test_a_fence_glued_to_the_end_of_a_line_still_opens_and_closes_a_block() -> None:
    # Olmo 3 RL-Zero Code ends its reasoning with "...as expected.```python"
    text = "So the code should work as expected.```python\n" + FINAL + "```\n\nThe function..."
    assert unglue_fences("as expected.```python") == "as expected.\n```python"
    assert extract_last_complete(text, EP).program == FINAL
    glued_close = "Answer:\n```python\n" + FINAL.rstrip("\n") + "```\nDone."
    assert extract_last_complete(glued_close, EP).program == FINAL
    assert unglue_fences("use ``` inline ``` here") == "use ``` inline ``` here"


def test_the_checks_grade_a_model_by_its_rule_in_its_native_format_only() -> None:
    from homog.checks.cli import native_rule

    models = load_model_registry(REPO / "configs" / "models.yaml")
    spec = resolve_model(ModelRef(lineage="olmo3_7b_rlzero", stage="rlzero_code"), models)
    assert native_rule(spec, spec.slug) == "whole_text_last_answer"
    assert native_rule(spec, spec.slug + "~base_fewshot") is None
    sibling = resolve_model(ModelRef(lineage="olmo31_7b_rlzero", stage="rlzero_code"), models)
    assert native_rule(sibling, sibling.slug) is None
