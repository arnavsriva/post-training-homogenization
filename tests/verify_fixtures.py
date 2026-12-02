"""Hand-written tasks in EvalPlus' format, and generation records for them (verifier tests).

The harnesses copy the structure of the published `evalplus/*` `test` fields (the `assertion`
helper, `check(candidate)` for HumanEval+, a top-level loop for MBPP+) with a few inputs, so
the tests run offline. The network tests (test_verify_network.py) use the real harnesses.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from homog.generate.shards import open_unit, write_shard
from homog.models.registry import DatasetEntry
from homog.tasks.prompts import Prompt, mbppplus_entry_point, mbppplus_prompt
from homog.verify.truncation import graded_record

ASSERTION = """
import numpy as np

def is_floats(x) -> bool:
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)):
        return all(isinstance(i, float) for i in x)
    if isinstance(x, np.ndarray):
        return x.dtype == np.float64 or x.dtype == np.float32
    return False


def assertion(out, exp, atol):
    exact_match = out == exp
    if atol == 0 and is_floats(exp):
        atol = 1e-6
    if not exact_match and atol != 0:
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert exact_match
"""

HE_PROMPT = (
    "from typing import List\n\n\n"
    "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
    '    """ Check if in given list of numbers, are any two numbers closer to each other than\n'
    "    given threshold.\n"
    "    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n"
    '    """\n'
)
HE_SOLUTION = (
    "    for i, a in enumerate(numbers):\n"
    "        for b in numbers[i + 1:]:\n"
    "            if abs(a - b) < threshold:\n"
    "                return True\n"
    "    return False\n"
)
HE_TEST = (
    ASSERTION
    + """

def check(candidate):
    inputs = [[[1.0, 2.0, 3.0], 0.5], [[1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3],
              [[1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05], [[1.1, 2.2, 3.1, 4.1, 5.1], 1.0]]
    results = [False, True, False, True]
    for i, (inp, exp) in enumerate(zip(inputs, results)):
        assertion(candidate(*inp), exp, 0)
"""
)

MBPP_TEST = (
    ASSERTION.replace(
        "    exact_match = out == exp\n",
        "    out = set(out)\n    exp = set(exp)\n    exact_match = out == exp\n",
    )
    + """

inputs = [[(3, 4, 5, 6), (5, 7, 4, 10)], [(1, 2, 3, 4), (5, 4, 3, 7)],
          [(11, 12, 14, 13), (17, 15, 14, 13)]]
results = [(4, 5), (3, 4), (13, 14)]
for i, (inp, exp) in enumerate(zip(inputs, results)):
    assertion(similar_elements(*inp), exp, 0)
"""
)
MBPP_CODE = (
    "def similar_elements(test_tup1, test_tup2):\n  return tuple(set(test_tup1) & set(test_tup2))\n"
)

# A HumanEval/32-like task with the published (broken) find_zero check line.
FZ_TEST = """
import math

def _poly(xs: list, x: float):
    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])


def check(candidate):
    inputs = [[[1, 2]], [[-6, 11, -6, 1]]]
    results = [0, 0]
    for i, (inp, exp) in enumerate(zip(inputs, results)):
        assert _poly(*candidate(*inp), inp) <= 0.0001
"""
FZ_PROMPT = 'import math\n\n\ndef find_zero(xs: list):\n    """Find x with poly(x) = 0."""\n'
FZ_SOLUTION = (
    "    lo, hi = -100.0, 100.0\n"
    "    f = lambda x: sum(c * x ** i for i, c in enumerate(xs))\n"
    "    for _ in range(200):\n"
    "        mid = (lo + hi) / 2\n"
    "        if (f(lo) < 0) == (f(mid) < 0):\n"
    "            lo = mid\n"
    "        else:\n"
    "            hi = mid\n"
    "    return lo\n"
)


def humaneval_prompt(task_id: str = "HumanEval/0") -> Prompt:
    return Prompt(
        task_id,
        "humanevalplus",
        HE_PROMPT,
        {
            "entry_point": "has_close_elements",
            "test": HE_TEST,
            "reference": HE_PROMPT + HE_SOLUTION,
            "solution": HE_SOLUTION,
        },
        split="test",
    )


def mbpp_prompt() -> Prompt:
    text = mbppplus_prompt(
        "Write a function to find the shared elements from the given two lists.",
        "assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))",
    )
    meta = {
        "entry_point": mbppplus_entry_point(MBPP_TEST),
        "test": MBPP_TEST,
        "test_imports": "",
        "reference": MBPP_CODE,
        "solution": MBPP_CODE,
    }
    return Prompt("Mbpp/2", "mbppplus", text, meta, split="test")


def find_zero_prompt() -> Prompt:
    meta = {
        "entry_point": "find_zero",
        "test": FZ_TEST,
        "reference": FZ_PROMPT + FZ_SOLUTION,
        "solution": FZ_SOLUTION,
    }
    return Prompt("HumanEval/32", "humanevalplus", FZ_PROMPT, meta, split="test")


def math_prompt(pid: str = "test/algebra/1.json", answer: str = "\\frac{1}{2}") -> Prompt:
    meta = {
        "answer": answer,
        "subject": "Algebra",
        "level": "1",
        "solution": f"$\\boxed{{{answer}}}$",
    }
    return Prompt(pid, "math500", "What is 1/2?", meta, split="test")


PREFILL = (
    "Below is a Python script with a self-contained function that solves the problem and "
    "passes corresponding tests:\n```python\n"
)


def gen_record(
    task: str,
    prompt_id: str,
    text: str,
    sample_idx: int = 0,
    prompt_format: str = "chat",
    finish_reason: str = "stop",
    model_id: str = "org/model",
    decoder: str = "native",
    stop: tuple[str, ...] = (),
    max_tokens: int = 384,
    n_input_tokens: int = 100,
) -> dict[str, Any]:
    """The fields of a generation record that verification and the status scan read."""
    code = task in ("humanevalplus", "mbppplus")
    n_tokens = max_tokens if finish_reason == "length" else min(max_tokens, 1 + len(text) // 4)
    return {
        "experiment": "exp",
        "model_id": model_id,
        "revision": "a" * 40,
        "resolved_sha": "a" * 40,
        "lineage": "lin",
        "stage": "st",
        "stage_kind": "test",
        "rl_step": None,
        "task": task,
        "split": "test",
        "prompt_id": prompt_id,
        "prompt_format": prompt_format,
        "assistant_text": PREFILL if code and prompt_format == "chat" else "",
        "decoding": {"name": decoder, "stop": list(stop), "max_tokens": max_tokens},
        "n_input_tokens": n_input_tokens,
        "sample_idx": sample_idx,
        "seed": 1,
        "text": text,
        "n_tokens": n_tokens,
        "finish_reason": finish_reason,
    }


def graded(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Records as the stage hands them to a verifier (D-045)."""
    return [graded_record(r) for r in records]


# --- a fake generation run on disk ------------------------------------------------------------


def write_generation_unit(
    root: Path,
    run: str,
    model_dir: str,
    task_dir: str,
    decoder: str,
    shards: list[list[dict[str, Any]]],
    fingerprint: dict[str, Any] | None = None,
) -> Path:
    """A generation unit as the engine writes it: one shard per list, and its manifest."""
    unit = root / run / model_dir / task_dir / decoder
    manifest = open_unit(unit, fingerprint or {"fake": run})
    for i, records in enumerate(shards):
        ids = list(dict.fromkeys(r["prompt_id"] for r in records))
        write_shard(unit, manifest, i, ids, records, None, "2026-12-01T00:00:00+00:00")
    return unit


def fake_loader(prompts: list[Prompt]) -> Callable[[DatasetEntry, str], list[Prompt]]:
    def load(entry: DatasetEntry, split: str) -> list[Prompt]:
        return [p for p in prompts if p.task == entry.task and p.split == split]

    return load


def he_prompts(n: int) -> list[Prompt]:
    return [humaneval_prompt(f"HumanEval/{i}") for i in range(n)]


SLOW_PASS = (
    "import time\n"
    + "def has_close_elements(numbers, threshold):\n"
    + ("    time.sleep(0.05)\n" + HE_SOLUTION)
)


def code_run(root: Path, run: str = "exp", n_prompts: int = 3, k: int = 3) -> list[Prompt]:
    """A HumanEval+ unit with one prompt per shard: k samples each (pass, fail, no code)."""
    prompts = he_prompts(n_prompts)
    texts = [SLOW_PASS, "def has_close_elements(numbers, threshold):\n    return False\n", "?"]
    shards = [
        [gen_record("humanevalplus", p.id, texts[s % len(texts)], s) for s in range(k)]
        for p in prompts
    ]
    write_generation_unit(root, run, "org__model@aaaaaaaaaaaa", "humanevalplus", "native", shards)
    return prompts
