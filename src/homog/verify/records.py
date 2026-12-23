"""The verdict record written for every generated sample (D-043)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

VERDICT_SCHEMA_VERSION = 2  # 2: truncation policy fields (D-045)

Status = Literal["pass", "fail", "extraction_failed"]
Outcome = Literal[
    # the program or answer was extracted and judged
    "pass",
    "wrong_answer",
    "runtime_error",
    "timeout",
    "memory",
    "crashed",
    "checker_error",
    # cut off at the token budget with no complete answer before the cutoff (D-045)
    "truncated_no_answer",
    # nothing to judge in a finished output (kept apart from wrong answers)
    "no_code",
    "syntax_error",
    "missing_entry_point",
    "no_answer",
]
EXTRACTION_FAILURES = frozenset({"no_code", "syntax_error", "missing_entry_point", "no_answer"})
# The tasks homog.verify grades, by verifier (NoveltyBench is scored by metrics only).
VERIFIER_OF_TASK = {"humanevalplus": "code", "mbppplus": "code", "math500": "math"}

# Fields that legitimately differ between two verifications of the same samples.
VOLATILE_VERDICT_FIELDS = frozenset({"exec_wall_s", "cache_hit", "timeout_s", "created_at"})


def status_of(outcome: str) -> Status:
    if outcome == "pass":
        return "pass"
    return "extraction_failed" if outcome in EXTRACTION_FAILURES else "fail"


@dataclass(frozen=True)
class Judgement:
    """A verifier's verdict on one sample, before identity fields are attached."""

    outcome: Outcome
    extraction_method: str | None = None  # fenced | bare | prompt+completion | boxed | answer_is
    n_code_blocks: int | None = None
    extracted: str | None = None  # the program run (code) or the final answer (math)
    expected: str | None = None  # math: the gold answer
    match: str | None = None  # math: string | math_verify | unparsed_answer | unparsed_gold
    error: str | None = None
    failed_test_index: int | None = None
    reference_ok: bool | None = None  # code: the reference solution passes on this machine
    timeout_s: float | None = None
    memory_limit_enforced: bool | None = None
    cache_hit: bool = False
    exec_wall_s: float | None = None


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VerdictRecord(_Strict):
    schema_version: int = VERDICT_SCHEMA_VERSION
    verifier: str  # code | math
    verifier_version: str
    # the sample (copied from its generation record)
    experiment: str
    model_id: str
    revision: str
    resolved_sha: str
    lineage: str
    stage: str
    stage_kind: str
    rl_step: int | None
    task: str
    split: str
    prompt_id: str
    prompt_format: str
    decoding: str
    sample_idx: int
    seed: int
    generation_shard: int
    generation_row: int  # line of the sample in its generation shard
    finish_reason: str  # as generation reported it
    # finish_reason == "length" and no stop sequence found at grading (D-045)
    truncated: bool
    stop_cut: str | None  # base few-shot: the stop string grading cut the text at
    n_tokens: int  # generated tokens
    max_tokens: int  # the sample's token budget
    # the verdict
    status: Status
    outcome: Outcome
    extraction_method: str | None
    answer_rule: str | None = None  # D-077; None: the prompt format's rule
    # D-078: a truncated sample of a reasoning format cut off before its reasoning ended. It
    # fails (truncated_no_answer); `lenient_*` grade it instead on the last complete answer in
    # the cut-off text (the appendix sensitivity). None for every other sample: as graded.
    cut_in_reasoning: bool = False
    lenient_status: Status | None = None
    lenient_outcome: Outcome | None = None
    n_code_blocks: int | None
    extracted: str | None
    expected: str | None
    match: str | None
    error: str | None
    failed_test_index: int | None
    reference_ok: bool | None
    timeout_s: float | None
    memory_limit_enforced: bool | None
    cache_hit: bool
    exec_wall_s: float | None
    platform: str
    created_at: str
