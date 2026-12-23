"""How truncated samples are graded (the author's Q-001 decision, D-045). Pure functions.

1. Base few-shot outputs are cut at the first stop sequence before grading: the record's own
   stop strings plus any extra grading stops from configs/verify.yaml. A base model that runs
   on into the next exemplar has a stop-sequence problem, not a length problem, so a sample cut
   this way is not truncated even if generation reported `finish_reason == "length"`.
2. A sample is truncated when generation stopped at its token budget and no stop sequence was
   found: `finish_reason == "length"` and no grading cut.
3. Truncated samples stay in pass@k's denominator (n is fixed per prompt) and are graded as
   they are. They pass only if a complete gradable answer exists before the cutoff (math: a
   closed `\\boxed{}` or a terminated "the answer is" statement; code: the extracted program
   passes the tests). Otherwise they fail with outcome `truncated_no_answer`, never an
   extraction failure, so extraction-failure counts describe finished outputs only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from homog.generate.stops import first_stop
from homog.models.registry import REASONING_FORMATS, AnswerRule
from homog.verify.records import EXTRACTION_FAILURES, Judgement

GRADING_POLICY = "truncation-1"  # D-045; part of every verdict unit's fingerprint


@dataclass(frozen=True)
class GradedText:
    text: str  # the generated text as graded (cut at a stop sequence for base few-shot)
    stop_cut: str | None  # the stop string grading cut at, if any
    truncated: bool


def answer_region(text: str, close: str | None, opened: bool) -> str:
    """raw_chat and reasoning_chat (D-064, D-070): the text after the last reasoning close tag.
    Without one, the whole text, unless the input ended inside an open reasoning block: then
    there is no answer."""
    if close and close in text:
        return text[text.rfind(close) + len(close) :]
    return "" if opened else text


def graded_text(
    record: Mapping[str, Any],
    extra_stops: Sequence[str] = (),
    answer_rule: AnswerRule | None = None,
) -> GradedText:
    """`answer_rule` "whole_text_last_answer" (D-077) grades the whole text of a reasoning
    format, even past a reasoning block the model never closed."""
    text = record["text"]
    stop_cut = None
    if record["prompt_format"] in REASONING_FORMATS and answer_rule != "whole_text_last_answer":
        text = answer_region(
            text, record.get("reasoning_close"), record.get("reasoning_open", False)
        )
    if record["prompt_format"] == "base_fewshot":
        hit = first_stop(text, (*record["decoding"]["stop"], *extra_stops))
        if hit is not None:
            text, stop_cut = text[: hit[0]], hit[1]
    return GradedText(text, stop_cut, record["finish_reason"] == "length" and stop_cut is None)


def graded_record(
    record: Mapping[str, Any],
    extra_stops: Sequence[str] = (),
    answer_rule: AnswerRule | None = None,
) -> dict[str, Any]:
    """The record as verifiers see it: `text` cut, plus `truncated`, `stop_cut`,
    `output_blank` (whether the whole generated text, reasoning included, is blank) and
    `answer_rule` (D-077; None: the format's rule)."""
    g = graded_text(record, extra_stops, answer_rule)
    return {**record, "text": g.text, "truncated": g.truncated, "stop_cut": g.stop_cut,
            "output_blank": not record["text"].strip(), "answer_rule": answer_rule}  # fmt: skip


def apply_policy(judgement: Judgement, truncated: bool) -> Judgement:
    """A truncated sample with nothing gradable fails as `truncated_no_answer`; the extraction
    failure it would otherwise be is kept in `error`."""
    if not truncated or judgement.outcome not in EXTRACTION_FAILURES:
        return judgement
    detail = judgement.outcome + (f": {judgement.error}" if judgement.error else "")
    return replace(judgement, outcome="truncated_no_answer", error=detail)
