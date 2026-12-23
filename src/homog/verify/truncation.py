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
4. Reasoning formats (raw_chat, reasoning_chat; the author's Q-015 decision, D-078): a truncated
   sample cut off before its reasoning ended never reached its answer, so it fails as
   `truncated_no_answer`, even if a complete answer appears earlier in the reasoning. The
   reasoning ends at the last reasoning close tag (`</think>`, D-064/D-070). With no close
   tag:
   - an input that opened a reasoning block (Think-SFT, the Think chain) is still inside it;
   - otherwise the reasoning is undelimited (the RL-Zero output format, including Olmo 3 RL-Zero
     Code under D-077, whose template opens a block it was not trained on). For code it ends
     where the first fenced code block opens: these models draft in prose and write the
     answer in a fence. For math the answer is the response's last line, so the reasoning ends
     only with the response, and a truncated sample has not reached it.
   A truncated sample whose reasoning ended is graded on its final-answer part only (for code,
   from the first fence on). The lenient sensitivity (`lenient=True`) grades a cut-off sample on
   its whole text by the last complete answer (code: D-077's `extract_last_complete`; math:
   D-042), for the appendix.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from homog.generate.stops import first_stop
from homog.models.registry import REASONING_FORMATS, AnswerRule
from homog.verify.code_extract import PYTHON_LANGS, unglue_fences
from homog.verify.records import EXTRACTION_FAILURES, VERIFIER_OF_TASK, Judgement

GRADING_POLICY = "truncation-1"  # D-045; part of every verdict unit's fingerprint
REASONING_CUTOFF = "reasoning-cutoff-1"  # D-078; in the fingerprint of reasoning-format units
_FENCE = re.compile(r"^ {0,3}```\s*([^\s`]*)")  # homog.verify.code_extract's fence


@dataclass(frozen=True)
class GradedText:
    text: str  # the generated text as graded (cut at a stop sequence for base few-shot)
    stop_cut: str | None  # the stop string grading cut at, if any
    truncated: bool
    cut_in_reasoning: bool = False  # D-078: truncated before its reasoning ended; text is ""


def answer_region(text: str, close: str | None, opened: bool) -> str:
    """raw_chat and reasoning_chat (D-064, D-070): the text after the last reasoning close tag.
    Without one, the whole text, unless the input ended inside an open reasoning block: then
    there is no answer."""
    if close and close in text:
        return text[text.rfind(close) + len(close) :]
    return "" if opened else text


def first_code_fence(text: str) -> int | None:
    """Offset of the line that opens the first fenced Python block (as homog.verify.code_extract
    reads fences), or None. Pass `unglue_fences(text)`, so fences glued to a line count."""
    pos, inside = 0, False
    for line in text.splitlines(keepends=True):
        m = _FENCE.match(line)
        if not inside and m:
            if m.group(1).lower() in PYTHON_LANGS:
                return pos
            inside = True  # another language's block: skip to its closing fence
        elif inside and m and not m.group(1) and line.strip().strip("`") == "":
            inside = False
        pos += len(line)
    return None


def reasoning_end(
    record: Mapping[str, Any], text: str, answer_rule: AnswerRule | None
) -> str | None:
    """D-078: the final-answer part of a truncated reasoning-format sample, or None if it was cut
    off before its reasoning ended. `text` is the whole generated text."""
    close = record.get("reasoning_close")
    if close and close in text:
        return text[text.rfind(close) + len(close) :]
    if record.get("reasoning_open", False) and answer_rule != "whole_text_last_answer":
        return None  # still inside the block its input opened (Think-SFT, the Think chain)
    kind = VERIFIER_OF_TASK.get(record["task"])
    if kind == "code":
        unglued = unglue_fences(text)
        at = first_code_fence(unglued)
        return None if at is None else unglued[at:]
    if kind == "math":
        return None  # the answer is the last line: the reasoning ends only with the response
    return text  # not graded (NoveltyBench): unchanged


def graded_text(
    record: Mapping[str, Any],
    extra_stops: Sequence[str] = (),
    answer_rule: AnswerRule | None = None,
    lenient: bool = False,
) -> GradedText:
    """`answer_rule` "whole_text_last_answer" (D-077) grades the whole text of a reasoning
    format, even past a reasoning block the model never closed. A truncated reasoning-format
    sample is graded on its final-answer part, or not at all if it was cut off inside its
    reasoning (D-078); `lenient` grades such a sample on its whole text instead."""
    text = record["text"]
    stop_cut = None
    reasoning = record["prompt_format"] in REASONING_FORMATS
    truncated = record["finish_reason"] == "length"  # no stops in the reasoning formats
    if reasoning and truncated:
        part = reasoning_end(record, text, answer_rule)
        if part is None:
            return GradedText(text if lenient else "", None, True, cut_in_reasoning=True)
        return GradedText(part, None, True)
    if reasoning and answer_rule != "whole_text_last_answer":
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
    lenient: bool = False,
) -> dict[str, Any]:
    """The record as verifiers see it: `text` cut, plus `truncated`, `stop_cut`,
    `output_blank` (whether the whole generated text, reasoning included, is blank),
    `answer_rule` (D-077; None: the format's rule) and `cut_in_reasoning` (D-078). With
    `lenient`, a sample cut off inside its reasoning keeps its whole text and is read by the last
    complete answer (whole_text_last_answer)."""
    g = graded_text(record, extra_stops, answer_rule, lenient)
    rule = "whole_text_last_answer" if lenient and g.cut_in_reasoning else answer_rule
    return {**record, "text": g.text, "truncated": g.truncated, "stop_cut": g.stop_cut,
            "output_blank": not record["text"].strip(), "answer_rule": rule,
            "cut_in_reasoning": g.cut_in_reasoning}  # fmt: skip


def apply_policy(judgement: Judgement, truncated: bool) -> Judgement:
    """A truncated sample with nothing gradable fails as `truncated_no_answer`; the extraction
    failure it would otherwise be is kept in `error`."""
    if not truncated or judgement.outcome not in EXTRACTION_FAILURES:
        return judgement
    detail = judgement.outcome + (f": {judgement.error}" if judgement.error else "")
    return replace(judgement, outcome="truncated_no_answer", error=detail)
