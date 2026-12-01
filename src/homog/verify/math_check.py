"""Answer equivalence for MATH-500 with math-verify (D-042).

`check` runs inside a worker process (homog.verify.pool) or, for small jobs, in the main
thread: math-verify's own timeouts use signal.alarm, which only works in a main thread, and a
sympy computation stuck in C code ignores it, so the pool also kills a worker that overruns.

Both answers are wrapped in `\\boxed{}` and parsed with math-verify's LaTeX extraction only. Its
plain-expression extraction is not used: it evaluates text with sympy's parse_expr, which is
unsafe on untrusted strings.
"""

from __future__ import annotations

from dataclasses import dataclass

from homog.verify.math_answer import canonical, clean


@dataclass(frozen=True)
class MathJob:
    gold: str
    answer: str
    parse_timeout_s: int = 5
    verify_timeout_s: int = 5
    float_rounding: int = 6
    numeric_precision: int = 15


@dataclass(frozen=True)
class MathResult:
    equivalent: bool
    match: str  # "string" | "math_verify" | "unparsed_answer" | "unparsed_gold"
    error: str | None = None


def check(job: MathJob) -> MathResult:
    if canonical(job.gold) == canonical(job.answer):
        return MathResult(True, "string")
    from math_verify import LatexExtractionConfig, parse, verify

    config = [LatexExtractionConfig(boxed_match_priority=0)]
    gold = parse("\\boxed{" + clean(job.gold) + "}", config, parsing_timeout=job.parse_timeout_s)
    if not gold:
        return MathResult(False, "unparsed_gold", f"math-verify cannot parse gold {job.gold!r}")
    answer = parse(
        "\\boxed{" + clean(job.answer) + "}", config, parsing_timeout=job.parse_timeout_s
    )
    if not answer:
        return MathResult(False, "unparsed_answer")
    ok = verify(
        gold,
        answer,
        float_rounding=job.float_rounding,
        numeric_precision=job.numeric_precision,
        timeout_seconds=job.verify_timeout_s,
    )
    return MathResult(bool(ok), "math_verify")
