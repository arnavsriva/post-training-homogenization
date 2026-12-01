"""Task prompts: one common Prompt type, pure parsers from dataset rows, and prompt subsets.

Order and ids are fixed by the pinned dataset revision (configs/datasets.yaml): prompts keep the
dataset's row order, and ids are the dataset's own (`HumanEval/0`, `Mbpp/2`,
`test/algebra/1234.json`, `curated-0`), so the same id always names the same problem (D-040).
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any

_URL = re.compile(r"https?://\S+")
# The last line of every MBPP+ harness calls the entry point: `assertion(<name>(*inp), exp, 0)`.
_MBPP_ENTRY = re.compile(r"assertion\((\w+)\(\*inp\)")


@dataclass(frozen=True)
class Prompt:
    """One evaluation problem.

    `text` is the task text substituted into a prompt template. `metadata` holds what other
    stages need, as strings:
      - code: `entry_point`, `test` (EvalPlus' executable harness), `reference` (a complete
        reference program), `solution` (the few-shot exemplar response, D-036); MBPP+ also has
        `test_imports`.
      - math: `answer` (gold final answer), `subject`, `level`, `solution`.
    """

    id: str
    task: str
    text: str
    metadata: Mapping[str, str] = field(default_factory=dict)
    _: KW_ONLY
    split: str


def _put(out: dict[str, str], key: str, value: Any) -> None:
    if value is not None:
        out[key] = str(value)


def parse_humanevalplus(rows: Iterable[Mapping[str, Any]], split: str) -> list[Prompt]:
    """HumanEval+ rows; the text is the function signature and docstring, as in EvalPlus."""
    out = []
    for r in rows:
        meta = {"entry_point": str(r["entry_point"])}
        _put(meta, "solution", r.get("canonical_solution"))
        _put(meta, "test", r.get("test"))
        if r.get("canonical_solution") is not None:
            meta["reference"] = str(r["prompt"]) + str(r["canonical_solution"])
        out.append(Prompt(str(r["task_id"]), "humanevalplus", str(r["prompt"]), meta, split=split))
    return out


def mbppplus_prompt(description: str, first_test: str) -> str:
    """EvalPlus MBPP+ prompt: the description (URLs removed) and first test in a docstring.

    Matches the `prompt` field of EvalPlus' MbppPlus v0.2.0 release for all 378 tasks (D-032).
    """
    return '"""\n' + _URL.sub("", description) + "\n" + first_test + '\n"""\n'


def mbppplus_entry_point(test: str) -> str:
    """The function the MBPP+ harness calls (MBPP+ rows have no entry_point field)."""
    found = _MBPP_ENTRY.findall(test)
    if not found:
        raise ValueError("MBPP+ harness does not call an entry point")
    return found[-1]


def parse_mbppplus(rows: Iterable[Mapping[str, Any]], split: str) -> list[Prompt]:
    out = []
    for r in rows:
        tests = list(r["test_list"])
        if not tests:
            raise ValueError(f"MBPP+ task {r['task_id']} has no test_list entry")
        meta: dict[str, str] = {}
        _put(meta, "solution", r.get("code"))
        imports = "\n".join(r.get("test_imports") or [])
        meta["test_imports"] = imports
        if r.get("test") is not None:
            meta["test"] = str(r["test"])
            meta["entry_point"] = mbppplus_entry_point(meta["test"])
        if r.get("code") is not None:
            meta["reference"] = (imports + "\n" if imports else "") + str(r["code"])
        out.append(
            Prompt(
                f"Mbpp/{r['task_id']}",  # EvalPlus task id
                "mbppplus",
                mbppplus_prompt(str(r["prompt"]), str(tests[0])),
                meta,
                split=split,
            )
        )
    return out


def parse_math500(rows: Iterable[Mapping[str, Any]], split: str) -> list[Prompt]:
    out = []
    for r in rows:
        meta = {"answer": str(r["answer"]), "subject": str(r["subject"]), "level": str(r["level"])}
        _put(meta, "solution", r.get("solution"))
        out.append(Prompt(str(r["unique_id"]), "math500", str(r["problem"]), meta, split=split))
    return out


def parse_noveltybench(rows: Iterable[Mapping[str, Any]], split: str) -> list[Prompt]:
    return [Prompt(str(r["id"]), "noveltybench", str(r["prompt"]), split=split) for r in rows]


PARSERS = {
    "humanevalplus": parse_humanevalplus,
    "mbppplus": parse_mbppplus,
    "math500": parse_math500,
    "noveltybench": parse_noveltybench,
}


def parse_rows(task: str, rows: Iterable[Mapping[str, Any]], split: str) -> list[Prompt]:
    if task not in PARSERS:
        raise KeyError(f"no parser for task {task!r}; known: {sorted(PARSERS)}")
    prompts = PARSERS[task](rows, split)
    ids = [p.id for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{task}/{split}: duplicate prompt ids")
    return prompts


def first_n(prompts: Sequence[Prompt], limit: int | None) -> list[Prompt]:
    """The first `limit` prompts in dataset order (all if None), for pilots."""
    if limit is None:
        return list(prompts)
    if limit <= 0:
        raise ValueError("limit must be positive")
    return list(prompts[:limit])


def _int_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:16], 16)


def select_subset(prompts: Sequence[Prompt], n: int | None, subset_seed: int) -> list[Prompt]:
    """A seeded random subset of `n` prompts, kept in dataset order; all prompts if n is None."""
    if n is None or n >= len(prompts):
        return list(prompts)
    if n <= 0:
        raise ValueError("n_prompts must be positive")
    first = prompts[0]
    rng = random.Random(_int_seed(subset_seed, first.task, first.split))
    keep = set(rng.sample(range(len(prompts)), n))
    return [p for i, p in enumerate(prompts) if i in keep]
