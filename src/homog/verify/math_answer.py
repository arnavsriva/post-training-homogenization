"""Final-answer extraction and normalization for MATH-500 (pure functions; D-042).

Extraction, in order:
  1. the content of the last `\\boxed{...}` (or `\\fbox{...}`, or `\\boxed 5`), braces balanced;
     if the last one is unterminated (truncated output), no boxed answer is taken, rather
     than an earlier, intermediate one;
  2. otherwise the text after the last "the answer is" / "final answer is" / "final answer:",
     up to the end of its math span (`$...$`, `\\(...\\)`, `\\[...\\]`) or sentence.
  3. raw_chat only (`answer_line=True`, D-064): the last line that starts with "Answer:", the
     format RL-Zero-Math's template asks for.
Nothing found is an extraction failure (`no_answer`), counted apart from wrong answers.

For a truncated sample (D-045) only a complete answer counts: a closed box (`\\boxed 5` must
be followed by something), or a stated answer that a closing math delimiter, a sentence end or
a line break ends before the cutoff ("the answer is 12" at the very end may be "125" cut off).

`canonical` is an aggressive string form used only for a fast exact-match path; equivalence
beyond it is decided by math-verify (homog.verify.math_check).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

AnswerMethod = Literal["boxed", "answer_is", "answer_line"]

_BOXED = re.compile(r"\\(?:boxed|fbox)(?![A-Za-z])")
_ANSWER_IS = re.compile(r"(?:final answer|the answer)\s*(?:is\b|:)\s*:?", re.IGNORECASE)
_ANSWER_LINE = re.compile(r"^[ \t*]*Answer[ \t]*:[ \t*]*(.*?)[ \t*]*$", re.MULTILINE)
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


def last_boxed(text: str, complete_only: bool = False) -> str | None:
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
        if token is None or (complete_only and token.end() == len(rest)):
            return None
        return token.group(1)
    return None


def _delimited(s: str) -> tuple[str, bool]:
    """(content of a leading math span, whether it is closed). An unclosed span (truncated
    text) runs to the end; text without a leading delimiter counts as closed."""
    s = s.strip()
    for left, right in _DELIMITERS:
        if s.startswith(left):
            end = s.find(right, len(left))
            return (s[len(left) : end], True) if end != -1 else (s[len(left) :], False)
    return s, True


def _strip_delimiters(s: str) -> str:
    return _delimited(s)[0]


def _stated(text: str) -> tuple[str, bool] | None:
    """(answer after the last "the answer is", whether something ends it before the text
    does: a closing math delimiter, a sentence end followed by more text, or a line break)."""
    matches = list(_ANSWER_IS.finditer(text))
    if not matches:
        return None
    lines = text[matches[-1].end() :].split("\n")
    idx = next((i for i, line in enumerate(lines) if line.strip()), None)
    if idx is None:
        return None
    head = lines[idx].strip().replace("**", "").strip()
    line_ended = idx < len(lines) - 1
    if head.startswith(("$", "\\(", "\\[")):
        answer, complete = _delimited(head)
    else:
        cut = _SENTENCE_END.search(head)
        answer = head[: cut.start()] if cut else head
        complete = line_ended or (cut is not None and cut.end() < len(head))
    answer = answer.strip().rstrip(".,;").strip()
    return (answer, complete) if answer else None


def answer_is(text: str, complete_only: bool = False) -> str | None:
    stated = _stated(text)
    if stated is None or (complete_only and not stated[1]):
        return None
    return stated[0]


def answer_line(text: str, complete_only: bool = False) -> str | None:
    """The content of the last "Answer: ..." line; complete only if a line break ends it."""
    matches = [m for m in _ANSWER_LINE.finditer(text) if m.group(1).strip()]
    if not matches:
        return None
    m = matches[-1]
    if complete_only and "\n" not in text[m.end() :]:
        return None
    answer, _ = _delimited(m.group(1).strip())
    return answer.strip().rstrip(".").strip() or None


def extract_answer(
    text: str, truncated: bool = False, answer_lines: bool = False
) -> AnswerExtraction:
    """The final answer; for a truncated sample, only a complete one (D-045)."""
    boxed = last_boxed(text, complete_only=truncated)
    if boxed is not None and boxed.strip():
        return AnswerExtraction(boxed.strip(), "boxed")
    stated = answer_is(text, complete_only=truncated)
    if stated is not None:
        boxed_inside = last_boxed(stated)
        return AnswerExtraction((boxed_inside or stated).strip(), "answer_is")
    if answer_lines:
        line = answer_line(text, complete_only=truncated)
        if line is not None:
            return AnswerExtraction((last_boxed(line) or line).strip(), "answer_line")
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
