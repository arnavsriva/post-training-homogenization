"""Verify code samples against the EvalPlus tests (HumanEval+, MBPP+; D-041).

The tests are EvalPlus' executable harnesses as published in the pinned `evalplus/*` Hub
datasets (`test` field): HumanEval+ defines `check(candidate)`, MBPP+ calls the entry point at
top level; both compare outputs with EvalPlus' `assertion` helper (exact match, or a float
tolerance). One harness is patched (HARNESS_PATCHES).

Before judging a task's samples on a machine, its reference solution is run through the same
sandbox. That tells whether the harness holds on this machine (`reference_ok`), and its wall
time sets the samples' timeout (configs/verify.yaml). Identical programs for the same problem
are run once and their result reused (`cache_hit`), within and across units of a process.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from homog.models.registry import CHAT_TEMPLATE_FORMATS
from homog.tasks.prompts import Prompt
from homog.verify.code_extract import (
    CodeExtraction,
    extract_chat,
    extract_completion,
    extract_last_complete,
)
from homog.verify.config import CodeSettings
from homog.verify.records import Judgement
from homog.verify.sandbox import ExecResult, SandboxLimits, memory_limit_enforced, run_program

CODE_VERIFIER_VERSION = "code-1"
CODE_TASKS = frozenset({"humanevalplus", "mbppplus"})

# task id -> (published line, replacement). HumanEval/32 (find_zero): the published harness
# calls `_poly(*candidate(*inp), inp)`, which unpacks the returned float and swaps the
# arguments, so even the reference solution fails; EvalPlus' own evaluator checks
# |poly(xs, x)| <= atol, which the replacement restores (D-041).
HARNESS_PATCHES: dict[str, tuple[str, str]] = {
    "HumanEval/32": (
        "assert _poly(*candidate(*inp), inp) <= 0.0001",
        "assert abs(_poly(*inp, candidate(*inp))) <= 0.0001",
    ),
}

Runner = Callable[[str, str, SandboxLimits], ExecResult]
QueryText = Callable[[Prompt], str]  # base_fewshot: the text a completion continues


def harness_for(prompt: Prompt) -> str:
    test = prompt.metadata["test"]
    if prompt.id in HARNESS_PATCHES:
        old, new = HARNESS_PATCHES[prompt.id]
        if test.count(old) != 1:
            raise ValueError(f"{prompt.id}: harness patch no longer applies; review it (D-041)")
        test = test.replace(old, new)
    if prompt.task == "humanevalplus":
        return test + f"\n\ncheck({prompt.metadata['entry_point']})\n"
    return test


def prompt_code(prompt: Prompt) -> str | None:
    """Code the task itself provides: HumanEval+ prompt imports and helpers, MBPP+ imports."""
    if prompt.task == "humanevalplus":
        return prompt.text
    return prompt.metadata.get("test_imports") or None


def extract_program(prompt: Prompt, record: Mapping[str, Any], query: QueryText) -> CodeExtraction:
    entry = prompt.metadata["entry_point"]
    if record["prompt_format"] in CHAT_TEMPLATE_FORMATS:  # reasoning formats: answer region
        response = record["assistant_text"] + record["text"]
        if record.get("answer_rule") == "whole_text_last_answer":  # D-077
            return extract_last_complete(
                response, entry, prompt_code(prompt), bool(record.get("truncated"))
            )
        return extract_chat(response, entry, prompt_code(prompt))
    return extract_completion(query(prompt), record["text"], entry, prompt_code(prompt))


@dataclass(frozen=True)
class ReferenceCheck:
    ok: bool
    wall_s: float
    outcome: str
    error: str | None


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class CodeVerifier:
    name = "code"
    version = CODE_VERIFIER_VERSION

    def __init__(
        self, settings: CodeSettings, query: QueryText, workers: int, run: Runner = run_program
    ) -> None:
        self.settings, self.query, self.run = settings, query, run
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers))  # each job is a subprocess
        self._references: dict[tuple[str, str], ReferenceCheck] = {}
        self._results: dict[tuple[str, str, str], ExecResult] = {}

    def fingerprint(self) -> dict[str, Any]:
        return {
            "verifier": self.name,
            "version": self.version,
            "settings": self.settings.model_dump(),
            "harness_patches": sorted(HARNESS_PATCHES),
        }

    def close(self) -> None:
        self._pool.shutdown()

    def references(self, prompts: Sequence[Prompt]) -> dict[str, ReferenceCheck]:
        """Run (once per process) each prompt's reference solution through its harness."""
        limits = SandboxLimits(self.settings.max_timeout_s, self.settings.memory_mb)
        missing = [p for p in prompts if (p.task, p.id) not in self._references]

        def one(p: Prompt) -> ReferenceCheck:
            r = self.run(p.metadata["reference"], harness_for(p), limits)
            return ReferenceCheck(r.outcome == "pass", r.wall_s, r.outcome, r.error)

        for p, ref in zip(missing, self._pool.map(one, missing), strict=True):
            self._references[(p.task, p.id)] = ref
        return {p.id: self._references[(p.task, p.id)] for p in prompts}

    def verify(
        self, records: Sequence[Mapping[str, Any]], prompts: Mapping[str, Prompt]
    ) -> list[Judgement]:
        used = list(dict.fromkeys(r["prompt_id"] for r in records))
        refs = self.references([prompts[i] for i in used])
        timeouts = {
            i: self.settings.timeout_for(refs[i].wall_s if refs[i].ok else None) for i in used
        }
        harnesses: dict[str, str] = {}
        extractions = [extract_program(prompts[r["prompt_id"]], r, self.query) for r in records]
        jobs: dict[tuple[str, str, str], tuple[str, str, SandboxLimits]] = {}
        for r, ext in zip(records, extractions, strict=True):
            if ext.program is None:
                continue
            p = prompts[r["prompt_id"]]
            key = (p.task, p.id, _sha(ext.program))
            if key not in self._results and key not in jobs:
                if p.id not in harnesses:
                    harnesses[p.id] = harness_for(p)
                limits = SandboxLimits(timeouts[p.id], self.settings.memory_mb)
                jobs[key] = (ext.program, harnesses[p.id], limits)
        fresh = dict(zip(jobs, self._pool.map(lambda j: self.run(*j), jobs.values()), strict=True))
        self._results.update(fresh)

        enforced = memory_limit_enforced()
        out: list[Judgement] = []
        for r, ext in zip(records, extractions, strict=True):
            p = prompts[r["prompt_id"]]
            common: dict[str, Any] = {
                "extraction_method": ext.source,
                "n_code_blocks": ext.n_blocks,
                "reference_ok": refs[p.id].ok,
                "memory_limit_enforced": enforced,
            }
            if ext.program is None:
                assert ext.failure is not None
                out.append(Judgement(outcome=ext.failure, error=ext.detail, **common))
                continue
            key = (p.task, p.id, _sha(ext.program))
            result = self._results[key]
            hit = fresh.pop(key, None) is None  # the first sample to use a fresh run owns it
            out.append(
                Judgement(
                    outcome=result.outcome,
                    extracted=ext.program,
                    error=result.error,
                    failed_test_index=result.failed_test_index,
                    timeout_s=timeouts[p.id],
                    cache_hit=hit,
                    exec_wall_s=None if hit else result.wall_s,
                    **common,
                )
            )
        return out
