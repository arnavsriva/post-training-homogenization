"""Verify MATH-500 samples: extract the final answer, then check it against the gold answer
with math-verify (D-042). Identical (gold, answer) pairs are checked once per process."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping, Sequence
from typing import Any

from homog.tasks.prompts import Prompt
from homog.verify.config import MathSettings
from homog.verify.math_answer import extract_answer
from homog.verify.math_check import MathJob, MathResult, check
from homog.verify.pool import KillablePool
from homog.verify.records import Judgement

MATH_VERIFIER_VERSION = "math-2"  # 2: complete answers only when truncated (D-045)
MATH_TASKS = frozenset({"math500"})


def _version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


class MathVerifier:
    name = "math"
    version = MATH_VERIFIER_VERSION

    def __init__(self, settings: MathSettings, workers: int) -> None:
        self.settings = settings
        self._pool: KillablePool[MathJob, MathResult] = KillablePool(
            check, workers, settings.hard_timeout_s
        )
        self._results: dict[tuple[str, str], MathResult | str] = {}  # str: checker error

    def fingerprint(self) -> dict[str, Any]:
        return {
            "verifier": self.name,
            "version": self.version,
            "settings": self.settings.model_dump(),
            "math_verify": _version("math-verify"),
            "latex2sympy2_extended": _version("latex2sympy2_extended"),
        }

    def close(self) -> None:
        self._pool.close()

    def _job(self, gold: str, answer: str) -> MathJob:
        s = self.settings
        return MathJob(
            gold,
            answer,
            s.parse_timeout_s,
            s.verify_timeout_s,
            s.float_rounding,
            s.numeric_precision,
        )

    def verify(
        self, records: Sequence[Mapping[str, Any]], prompts: Mapping[str, Prompt]
    ) -> list[Judgement]:
        """`records` as graded by the stage: text cut at stops, `truncated` set (D-045)."""
        extractions = [
            extract_answer(
                r["assistant_text"] + r["text"],
                truncated=r["truncated"],
                answer_lines=r["prompt_format"] == "raw_chat",  # D-064
            )
            for r in records
        ]
        golds = [prompts[r["prompt_id"]].metadata["answer"] for r in records]
        pairs = list(
            dict.fromkeys(
                (g, e.answer)
                for g, e in zip(golds, extractions, strict=True)
                if e.answer is not None and (g, e.answer) not in self._results
            )
        )
        results = self._pool.map([self._job(g, a) for g, a in pairs])
        fresh = set(pairs)
        for pair, res in zip(pairs, results, strict=True):
            self._results[pair] = res.value if res.value is not None else (res.error or "error")
        out: list[Judgement] = []
        for gold, ext in zip(golds, extractions, strict=True):
            if ext.answer is None:
                out.append(Judgement(outcome="no_answer", expected=gold))
                continue
            pair = (gold, ext.answer)
            hit = pair not in fresh
            fresh.discard(pair)
            res = self._results[pair]
            common: dict[str, Any] = {
                "extraction_method": ext.method,
                "extracted": ext.answer,
                "expected": gold,
                "cache_hit": hit,
            }
            if isinstance(res, str):
                out.append(Judgement(outcome="checker_error", error=res, **common))
            elif res.match == "unparsed_gold":
                out.append(
                    Judgement(outcome="checker_error", match=res.match, error=res.error, **common)
                )
            else:
                outcome = "pass" if res.equivalent else "wrong_answer"
                out.append(Judgement(outcome=outcome, match=res.match, error=res.error, **common))
        return out
