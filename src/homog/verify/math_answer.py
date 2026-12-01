"""Final-answer extraction and normalization for MATH-500 (pure functions; D-042).

Extraction, in order:
  1. the content of the last `\\boxed{...}` (or `\\fbox{...}`, or `\\boxed 5`), braces balanced;
     if the last one is unterminated (truncated output), no boxed answer is taken, rather
     than an earlier, intermediate one;
  2. otherwise the text after the last "the answer is" / "final answer is" / "final answer:",
     up to the end of its math span (`$...$`, `\\(...\\)`, `\\[...\\]`) or sentence.
Nothing found is an extraction failure (`no_answer`), counted apart from wrong answers.

`canonical` is an aggressive string form used only for a fast exact-match path; equivalence
beyond it is decided by math-verify (homog.verify.math_check).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

AnswerMethod = Literal["boxed", "answer_is"]

_BOXED = re.compile(r"\\(?:boxed|fbox)(?![A-Za-z])")
_ANSWER_IS = re.compile(r"(?:final answer|the answer)\s*(?:is\b|:)\s*:?", re.IGNORECASE)
_SENTENCE_END = re.compile(r"\.(?=\s|$)")
_DELIMITERS = (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$"))


@dataclass(frozen=True)
class AnswerExtraction:
    answer: str | None
    method: AnswerMethod | None

    @property
    def failed(self) -> bool:
        return self.answer is None


def _braced(text: str, start: int) -> str | None:
    """Content of the brace group opening at text[start] == "{", or None if unterminated."""
    depth = 0
    for j in range(start, len(text)):
        c = text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : j]
    return None


def last_boxed(text: str) -> str | None:
    matches = list(_BOXED.finditer(text))
    if not matches:
        return None
    i = matches[-1].end()
    rest = text[i:]
    stripped = rest.lstrip(" ")
    if stripped.startswith("{"):
        return _braced(text, i + len(rest) - len(stripped))
    if rest[:1] == " ":  # \boxed 5
        token = re.match(r"\s*([^\s$]+)", rest)
        return token.group(1) if token else None
    return None


def _strip_delimiters(s: str) -> str:
    """Content of a leading math span; an unclosed span (truncated text) runs to the end."""
    s = s.strip()
    for left, right in _DELIMITERS:
        if s.startswith(left):
            end = s.find(right, len(left))
            return s[len(left) : end] if end != -1 else s[len(left) :]
    return s


def answer_is(text: str) -> str | None:
    matches = list(_ANSWER_IS.finditer(text))
    if not matches:
        return None
    rest = text[matches[-1].end() :]
    lines = [line for line in rest.split("\n")]
    head = lines[0].strip() or next((line.strip() for line in lines[1:] if line.strip()), "")
    head = head.replace("**", "").strip()
    if head.startswith(("$", "\\(", "\\[")):
        answer = _strip_delimiters(head)
    else:
        cut = _SENTENCE_END.search(head)
        answer = head[: cut.start()] if cut else head
    answer = answer.strip().rstrip(".,;").strip()
    return answer or None


def extract_answer(text: str) -> AnswerExtraction:
    boxed = last_boxed(text)
    if boxed is not None and boxed.strip():
        return AnswerExtraction(boxed.strip(), "boxed")
    stated = answer_is(text)
    if stated is not None:
        boxed_inside = last_boxed(stated)
        return AnswerExtraction((boxed_inside or stated).strip(), "answer_is")
    return AnswerExtraction(None, None)


_REMOVE = (
    "\\displaystyle",
    "\\left",
    "\\right",
    "\\!",
    "\\,",
    "\\;",
    "\\:",
    "\\ ",
    "^\\circ",
    "^{\\circ}",
    "°",
    "\\%",
    "%",
    "\\$",
)


def clean(answer: str) -> str:
    """Light cleanup before math-verify parses an answer: delimiters, trailing punctuation."""
    s = _strip_delimiters(answer.strip())
    return s.strip().rstrip(".").strip()


def canonical(answer: str) -> str:
    """Aggressive string form for the exact-match fast path (never for a mismatch verdict)."""
    s = clean(answer)
    for token in _REMOVE:
        s = s.replace(token, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{\s*([^{}]*?)\s*\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^{}]*?)\s*\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s
