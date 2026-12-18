"""The reasoning of a math solution with its final answer removed (RQ2; D-050). Pure.

Correct solutions to one problem share the final answer, so embedding it would pull every
pair together by the same amount and say nothing about how they got there. Before the math
strategy view embeds a correct solution, `strip_final_answer` removes:
  1. every `\\boxed{...}` / `\\fbox{...}` group (balanced braces) and `\\boxed 5` form, and
  2. the last "the answer is" / "final answer is" / "final answer:" statement, from the
     phrase to the end of its line.
The answer may still appear inside the reasoning ("so x = 5"); that is part of the reasoning.
"""

from __future__ import annotations

import re

MATH_STRATEGY_VIEW = "strip-answer-1"  # bump when the stripping changes; part of fingerprints

_BOXED = re.compile(r"\\(?:boxed|fbox)(?![A-Za-z])")
_ANSWER_IS = re.compile(r"(?:\bthe\s+)?(?:final\s+)?answer\s*(?:is\b|:)", re.IGNORECASE)
_EMPTY_MATH = re.compile(r"\$\s*\$|\\\(\s*\\\)|\\\[\s*\\\]")


def _box_end(text: str, after: int) -> int:
    """End of the box argument starting at `after` (just past `\\boxed`)."""
    j = after
    while j < len(text) and text[j] == " ":
        j += 1
    if j < len(text) and text[j] == "{":
        depth = 0
        for k in range(j, len(text)):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    return k + 1
        return len(text)  # unterminated (truncated): drop the rest
    token = re.match(r"\s*[^\s$]+", text[after:])
    return after + token.end() if token else after


def strip_boxes(text: str) -> str:
    out, pos = [], 0
    for m in _BOXED.finditer(text):
        if m.start() < pos:
            continue  # inside a box already removed
        out.append(text[pos : m.start()])
        pos = _box_end(text, m.end())
    out.append(text[pos:])
    return "".join(out)


def strip_final_answer(text: str) -> str:
    text = strip_boxes(text)
    matches = list(_ANSWER_IS.finditer(text))
    if matches:
        m = matches[-1]
        end = text.find("\n", m.end())
        text = text[: m.start()] + ("" if end == -1 else text[end:])
    text = _EMPTY_MATH.sub("", text)
    return text.strip()
