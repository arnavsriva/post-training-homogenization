"""Code verification in the sandbox: hand-written correct, incorrect and unparseable samples
for HumanEval+ and MBPP+, and every way a program can fail (D-041)."""

import platform
from collections.abc import Callable

import pytest

from homog.tasks.prompts import Prompt
from homog.verify.code_verifier import CodeVerifier, harness_for
from homog.verify.config import CodeSettings
from homog.verify.records import status_of
from homog.verify.sandbox import ExecResult, SandboxLimits, run_program
from verify_fixtures import (
    HE_SOLUTION,
    find_zero_prompt,
    gen_record,
    graded,
    humaneval_prompt,
    mbpp_prompt,
)

FAST = CodeSettings(timeout_factor=4.0, min_timeout_s=2.0, max_timeout_s=10.0, memory_mb=1024)
HE_DEF = "def has_close_elements(numbers, threshold):\n"


def _verifier(run: Callable[[str, str, SandboxLimits], ExecResult] = run_program) -> CodeVerifier:
    return CodeVerifier(FAST, query=lambda p: p.text, workers=4, run=run)


def _verify(prompt: Prompt, samples: list[tuple[str, str]], v: CodeVerifier | None = None):
    v = v or _verifier()
    records = [
        gen_record(prompt.task, prompt.id, text, i, fmt) for i, (fmt, text) in enumerate(samples)
    ]
    return v.verify(graded(records), {prompt.id: prompt})


def test_humaneval_correct_incorrect_and_unparseable() -> None:
    p = humaneval_prompt()
    out = _verify(
        p,
        [
            ("chat", HE_DEF + HE_SOLUTION),  # correct
            ("chat", HE_DEF + "    return False\n"),  # incorrect: fails test 1
            ("chat", "I am not sure how to solve this."),  # unparseable: no code
            ("chat", HE_DEF + "    for i in range(len(numbers)):\n        if numbers[i] >"),
            ("base_fewshot", HE_SOLUTION),  # base completion of the prompt, correct
            ("base_fewshot", "    return True\n"),  # base, incorrect
        ],
    )
    assert [j.outcome for j in out] == [
        "pass",
        "wrong_answer",
        "no_code",
        "syntax_error",
        "pass",
        "wrong_answer",
    ]
    assert [status_of(j.outcome) for j in out] == [
        "pass",
        "fail",
        "extraction_failed",
        "extraction_failed",
        "pass",
        "fail",
    ]
    assert out[1].failed_test_index == 1 and out[5].failed_test_index == 0
    assert out[0].extraction_method == "fenced" and out[4].extraction_method == "prompt+completion"
    assert out[0].extracted is not None and out[2].extracted is None
    assert all(j.reference_ok for j in out)
    assert out[0].timeout_s == FAST.min_timeout_s  # 4 x a fast reference < the floor


def test_mbpp_correct_incorrect_and_unparseable() -> None:
    p = mbpp_prompt()
    out = _verify(
        p,
        [
            ("chat", "def similar_elements(a, b):\n    return tuple(set(a) & set(b))\n"),
            ("chat", "def similar_elements(a, b):\n    return tuple(set(a) | set(b))\n"),
            ("chat", "def shared(a, b):\n    return tuple(set(a) & set(b))\n"),  # wrong name
            ("chat", "```\nThe answer uses sets.\n```"),
            ("base_fewshot", "def similar_elements(a, b):\n    return set(a).intersection(b)\n"),
        ],
    )
    assert [j.outcome for j in out] == [
        "pass",
        "wrong_answer",
        "missing_entry_point",
        "no_code",
        "pass",
    ]
    assert out[1].failed_test_index == 0


def test_runtime_errors_timeouts_and_crashes_are_test_failures() -> None:
    p = humaneval_prompt()
    out = _verify(
        p,
        [
            ("chat", HE_DEF + "    return numbers[100]\n"),
            ("chat", HE_DEF + "    while True:\n        pass\n"),
            ("chat", "import os\n" + HE_DEF + "    os._exit(0)\n"),
            ("chat", "import sys\n" + HE_DEF + "    sys.exit(0)\n"),
            ("chat", HE_DEF + "    assert len(numbers) < 3\n    return False\n"),
            ("chat", "import shutil\n" + HE_DEF + "    shutil.rmtree('/')\n"),
        ],
    )
    assert [j.outcome for j in out] == [
        "runtime_error",
        "timeout",
        "crashed",
        "runtime_error",
        "runtime_error",  # an assert inside the solution is not a failed test
        "runtime_error",  # the reliability guard disabled rmtree
    ]
    assert out[0].error is not None and out[0].error.startswith("IndexError")
    assert "NoneType" in (out[5].error or "")


@pytest.mark.skipif(platform.system() != "Linux", reason="RLIMIT_AS is enforced on Linux only")
def test_memory_limit_on_linux() -> None:
    (j,) = _verify(humaneval_prompt(), [("chat", HE_DEF + "    x = bytearray(4 * 1024**3)\n")])
    assert j.outcome == "memory" and j.memory_limit_enforced


def test_identical_programs_run_once_and_are_marked_as_cache_hits() -> None:
    calls = []

    def counting(solution: str, harness: str, limits: SandboxLimits) -> ExecResult:
        calls.append(solution)
        return run_program(solution, harness, limits)

    v = _verifier(counting)
    p = humaneval_prompt()
    same = ("chat", HE_DEF + HE_SOLUTION)
    out = _verify(p, [same, same, ("chat", HE_DEF + "    return True\n"), same], v)
    assert [j.outcome for j in out] == ["pass", "pass", "wrong_answer", "pass"]
    assert [j.cache_hit for j in out] == [False, True, False, True]
    assert len(calls) == 1 + 2  # the reference, then two distinct programs
    again = _verify(p, [same], v)  # a later shard reuses the result too
    assert again[0].cache_hit and len(calls) == 3


def test_a_failing_reference_is_flagged_and_gets_the_maximum_timeout() -> None:
    p = humaneval_prompt()
    broken = Prompt(
        p.id, p.task, p.text, {**p.metadata, "reference": HE_DEF + "    return 0\n"}, split="test"
    )
    (j,) = _verify(broken, [("chat", HE_DEF + HE_SOLUTION)])
    assert j.outcome == "pass" and j.reference_ok is False and j.timeout_s == FAST.max_timeout_s


def test_humaneval_32_harness_patch() -> None:
    p = find_zero_prompt()
    assert "abs(_poly(*inp, candidate(*inp)))" in harness_for(p)
    published = p.metadata["test"] + "\ncheck(find_zero)\n"
    unpatched = run_program(p.metadata["reference"], published, SandboxLimits(10))
    assert unpatched.outcome == "runtime_error"  # the published line fails the reference
    out = _verify(p, [("base_fewshot", "    return 0.0\n")])
    assert out[0].reference_ok and out[0].outcome == "wrong_answer"
    stale = Prompt(
        p.id, p.task, p.text, {**p.metadata, "test": "def check(c):\n    pass\n"}, split="test"
    )
    with pytest.raises(ValueError, match="patch no longer applies"):
        harness_for(stale)
