"""Verifiers on the real pinned datasets (Hub, or a warm HF cache): every reference solution
passes its EvalPlus harness, every MATH-500 reference solution verifies, and hand-written
correct, incorrect and unparseable answers to real problems get the right verdicts. Run with
`pytest -m network`."""

import platform
from pathlib import Path

import pytest

from homog.models.registry import load_dataset_registry
from homog.tasks.loading import load_task_prompts
from homog.verify.code_verifier import CodeVerifier
from homog.verify.config import CodeSettings, MathSettings
from homog.verify.math_verifier import MathVerifier
from verify_fixtures import gen_record, graded

REPO = Path(__file__).resolve().parents[1]
DATASETS = load_dataset_registry(REPO / "configs" / "datasets.yaml")
# Mbpp/590 (polar_rect) compares nested floats exactly; its published expected value differs
# from macOS arm64's libm in the last digit (OBSERVATIONS 2026-12-01).
PLATFORM_DEPENDENT = {"Mbpp/590"}


def _prompts(task: str):
    return load_task_prompts(DATASETS.get(task))


@pytest.mark.network
def test_dataset_sizes_and_stable_ids() -> None:
    sizes = {t: len(_prompts(t)) for t in ("humanevalplus", "mbppplus", "math500")}
    assert sizes == {"humanevalplus": 164, "mbppplus": 378, "math500": 500}
    nb = load_task_prompts(DATASETS.get("noveltybench"), "curated")
    assert [p.id for p in nb] == [f"curated-{i}" for i in range(100)]
    assert [p.id for p in _prompts("humanevalplus")[:2]] == ["HumanEval/0", "HumanEval/1"]


@pytest.mark.network
def test_every_reference_solution_passes_its_harness() -> None:
    v = CodeVerifier(CodeSettings(), query=lambda p: p.text, workers=8)
    prompts = _prompts("humanevalplus") + _prompts("mbppplus")
    refs = v.references(prompts)
    failed = {pid for pid, r in refs.items() if not r.ok}
    v.close()
    assert failed <= PLATFORM_DEPENDENT, failed
    if platform.system() == "Linux":
        assert not failed


@pytest.mark.network
def test_hand_written_answers_to_real_code_problems() -> None:
    he = {p.id: p for p in _prompts("humanevalplus")}
    mb = {p.id: p for p in _prompts("mbppplus")}
    v = CodeVerifier(CodeSettings(), query=lambda p: p.text, workers=4)
    he_cases = [
        ("chat", "def has_close_elements(numbers, threshold):\n    s = sorted(numbers)\n"
         "    return any(b - a < threshold for a, b in zip(s, s[1:]))\n", "pass"),
        ("chat", "def has_close_elements(numbers, threshold):\n    return False\n", "wrong_answer"),
        ("chat", "Use a sorted list and compare neighbours.", "no_code"),
        ("base_fewshot", "    return any(abs(a - b) < threshold\n"
         "               for i, a in enumerate(numbers) for b in numbers[i + 1:])\n", "pass"),
    ]  # fmt: skip
    mb_cases = [
        ("chat", "def similar_elements(a, b):\n    return tuple(set(a) & set(b))\n", "pass"),
        ("chat", "def similar_elements(a, b):\n    return tuple(a)\n", "wrong_answer"),
        ("chat", "def similar_elements(a, b):\n    return tuple(set(a) &", "syntax_error"),
        ("base_fewshot", "def similar_elements(a, b):\n    return set(a) & set(b)\n", "pass"),
    ]
    for prompts, pid, task, cases in (
        (he, "HumanEval/0", "humanevalplus", he_cases),
        (mb, "Mbpp/2", "mbppplus", mb_cases),
    ):
        records = [gen_record(task, pid, text, i, fmt) for i, (fmt, text, _) in enumerate(cases)]
        out = v.verify(graded(records), prompts)
        assert [j.outcome for j in out] == [c[2] for c in cases], pid
    v.close()


@pytest.mark.network
def test_math500_reference_solutions_and_wrong_answers() -> None:
    prompts = {p.id: p for p in _prompts("math500")}
    records = [gen_record("math500", pid, p.metadata["solution"]) for pid, p in prompts.items()]
    wrong = [
        gen_record("math500", pid, f"The answer is $\\boxed{{{p.metadata['answer']}+1}}$.", 1)
        for pid, p in list(prompts.items())[:50]
    ]
    v = MathVerifier(MathSettings(), workers=2)
    out = v.verify(graded(records + wrong), prompts)
    v.close()
    assert [j.outcome for j in out[:500]] == ["pass"] * 500
    assert sum(j.outcome == "pass" for j in out[500:]) == 0
