"""Task prompts: pure parsers from dataset rows, and deterministic prompt subsets."""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_URL = re.compile(r"https?://\S+")


@dataclass(frozen=True)
class TaskPrompt:
    task: str
    split: str
    prompt_id: str
    prompt: str  # the task text substituted into a prompt template
    # e.g. "solution": the dataset's reference solution, used for few-shot exemplars (D-036)
    meta: Mapping[str, str] = field(default_factory=dict)


def _solution(row: Mapping[str, Any], key: str) -> dict[str, str]:
    return {"solution": str(row[key])} if row.get(key) is not None else {}


def parse_humanevalplus(rows: Iterable[Mapping[str, Any]], split: str) -> list[TaskPrompt]:
    """HumanEval+ rows; the prompt is the function signature and docstring, as in EvalPlus."""
    return [
        TaskPrompt(
            task="humanevalplus",
            split=split,
            prompt_id=str(r["task_id"]),
            prompt=str(r["prompt"]),
            meta={"entry_point": str(r["entry_point"]), **_solution(r, "canonical_solution")},
        )
        for r in rows
    ]


def mbppplus_prompt(description: str, first_test: str) -> str:
    """EvalPlus MBPP+ prompt: the description (URLs removed) and first test in a docstring.

    Matches the `prompt` field of EvalPlus' MbppPlus v0.2.0 release for all 378 tasks (D-032).
    """
    return '"""\n' + _URL.sub("", description) + "\n" + first_test + '\n"""\n'


def parse_mbppplus(rows: Iterable[Mapping[str, Any]], split: str) -> list[TaskPrompt]:
    out = []
    for r in rows:
        tests = list(r["test_list"])
        if not tests:
            raise ValueError(f"MBPP+ task {r['task_id']} has no test_list entry")
        out.append(
            TaskPrompt(
                task="mbppplus",
                split=split,
                prompt_id=f"Mbpp/{r['task_id']}",  # EvalPlus task id
                prompt=mbppplus_prompt(str(r["prompt"]), str(tests[0])),
                meta=_solution(r, "code"),
            )
        )
    return out


def parse_math500(rows: Iterable[Mapping[str, Any]], split: str) -> list[TaskPrompt]:
    return [
        TaskPrompt(
            task="math500",
            split=split,
            prompt_id=str(r["unique_id"]),
            prompt=str(r["problem"]),
            meta={
                "answer": str(r["answer"]),
                "subject": str(r["subject"]),
                "level": str(r["level"]),
                **_solution(r, "solution"),
            },
        )
        for r in rows
    ]


def parse_noveltybench(rows: Iterable[Mapping[str, Any]], split: str) -> list[TaskPrompt]:
    return [
        TaskPrompt(
            task="noveltybench", split=split, prompt_id=str(r["id"]), prompt=str(r["prompt"])
        )
        for r in rows
    ]


PARSERS = {
    "humanevalplus": parse_humanevalplus,
    "mbppplus": parse_mbppplus,
    "math500": parse_math500,
    "noveltybench": parse_noveltybench,
}


def parse_rows(task: str, rows: Iterable[Mapping[str, Any]], split: str) -> list[TaskPrompt]:
    if task not in PARSERS:
        raise KeyError(f"no parser for task {task!r}; known: {sorted(PARSERS)}")
    prompts = PARSERS[task](rows, split)
    ids = [p.prompt_id for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{task}/{split}: duplicate prompt ids")
    return prompts


def _int_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:16], 16)


def select_subset(
    prompts: Sequence[TaskPrompt], n: int | None, subset_seed: int
) -> list[TaskPrompt]:
    """A seeded random subset of `n` prompts, kept in dataset order; all prompts if n is None."""
    if n is None or n >= len(prompts):
        return list(prompts)
    if n <= 0:
        raise ValueError("n_prompts must be positive")
    first = prompts[0]
    rng = random.Random(_int_seed(subset_seed, first.task, first.split))
    keep = set(rng.sample(range(len(prompts)), n))
    return [p for i, p in enumerate(prompts) if i in keep]
