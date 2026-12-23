"""Extract the program to test from a model response (pure functions; D-041).

The candidate sources depend on the prompt format:
  - chat: the Python code blocks of the response (assistant prefill + generated text, so the
    prefill's opening fence counts). An unclosed final block (a truncated or stop-cut response)
    counts too. A response with no fenced block is read as bare code.
  - base_fewshot: the task's prompt text followed by the completion, as EvalPlus runs base
    models (the completion continues the function the prompt opens).

Each candidate is reduced to its longest syntactically valid span made of whole top-level
statements, which drops prose before or after the code and a statement cut off by truncation.
The program keeps the entry point's definition from the last candidate that defines it, plus
everything it reaches by name (helper functions, classes, constants, imports), from any
candidate or from the task prompt itself (lowest priority), in source order. Unreferenced
top-level statements (example calls, prints, `if __name__ == "__main__":` blocks, tests) are
dropped, as EvalPlus' sanitizer does.

Failures, kept apart from test failures (the paper needs the distinction):
  - no_code: no function or class definition anywhere (prose only, empty, a comment);
  - syntax_error: definitions that do not parse (invalid syntax, or a function cut off by
    truncation before its body is valid);
  - missing_entry_point: parseable code that never defines the entry point (e.g. a renamed
    function).
A function cut off by truncation where the cut still parses (a docstring-only body, a
dangling `x = s.split`) is run like any other program; its verdict carries `truncated`.

`extract_last_complete` is the `whole_text_last_answer` rule (D-077), for a checkpoint whose
trained output is reasoning followed by a final answer, with code drafts on the way. Only the
last complete, syntactically valid fenced Python block counts (an unclosed block, a block that
does not parse, and every earlier draft are ignored); with no fences, the last top-level
definition of the entry point that parses and ends before the text does. Helpers come from that
block and the task prompt only. A function still being written at the budget's cutoff is never
taken. A fence glued to the end of a line ("as expected.```python", "return x```") is read as a
fence on its own line: Olmo 3 RL-Zero Code opens its final answer that way.
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

CodeFailure = Literal["no_code", "syntax_error", "missing_entry_point"]
Source = Literal["fenced", "bare", "prompt+completion"]

PYTHON_LANGS = frozenset({"", "python", "py", "python3", "py3"})
_FENCE = re.compile(r"^ {0,3}```\s*([^\s`]*)")
_STATEMENT_START = re.compile(r"^(?:def |class |import |from |@|async def )")
_ANY_DEF = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+\w+", re.M)
_PARSE_ERRORS = (SyntaxError, ValueError, RecursionError, MemoryError)
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@dataclass(frozen=True)
class FencedBlock:
    lang: str
    code: str
    closed: bool


@dataclass(frozen=True)
class CodeExtraction:
    program: str | None  # None when extraction failed
    failure: CodeFailure | None
    source: Source
    n_blocks: int  # fenced Python blocks found (0 for bare code and base completions)
    detail: str = ""


def fenced_blocks(text: str) -> list[FencedBlock]:
    """Markdown code blocks in order; a block still open at the end is returned unclosed."""
    blocks: list[FencedBlock] = []
    lang: str | None = None
    body: list[str] = []
    for line in text.splitlines():
        m = _FENCE.match(line)
        if lang is None:
            if m:
                lang, body = m.group(1).lower(), []
        elif m and not m.group(1) and line.strip().strip("`") == "":
            blocks.append(FencedBlock(lang, "\n".join(body) + "\n", closed=True))
            lang = None
        else:
            body.append(line)
    if lang is not None:
        blocks.append(FencedBlock(lang, "\n".join(body) + "\n", closed=False))
    return blocks


def _parses(code: str) -> ast.Module | None:
    try:
        return ast.parse(code)
    except _PARSE_ERRORS:
        return None


def _has_code(code: str) -> bool:
    module = _parses(code)
    return module is not None and bool(module.body)


def parseable_span(code: str) -> str | None:
    """`code` if it parses; else its longest span of whole top-level statements that parses."""
    if _parses(code) is not None:
        return code
    lines = code.splitlines()
    starts = [i for i, line in enumerate(lines) if _STATEMENT_START.match(line)]
    # A span may end only where a new top-level line begins, so a function is never cut inside
    # its body (a truncated function is dropped, not run half-written).
    ends = sorted({i for i, line in enumerate(lines) if line[:1].strip()} | {len(lines)})
    best: tuple[int, int] | None = None
    for s in starts:
        for e in reversed(ends):
            if e <= s or (best is not None and e - s <= best[1] - best[0]):
                break
            if _parses("\n".join(lines[s:e])) is not None:
                best = (s, e)
                break
    return None if best is None else "\n".join(lines[best[0] : best[1]]).rstrip() + "\n"


# --- dependency closure -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Node:
    block: int  # -1 for the task prompt
    start: int  # 1-based first line (decorators included)
    end: int
    node: ast.stmt


def _bound_names(node: ast.stmt) -> list[str]:
    if isinstance(node, _DEFS):
        return [node.name]
    if isinstance(node, ast.Import | ast.ImportFrom):
        return [(a.asname or a.name).split(".")[0] for a in node.names if a.name != "*"]
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign | ast.AugAssign):
        targets = [node.target]
    return [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]


def _loads(nodes: Sequence[ast.AST]) -> set[str]:
    return {
        n.id
        for root in nodes
        for n in ast.walk(root)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def _used_names(node: ast.stmt) -> set[str]:
    """Names a top-level statement reads from module scope. For a function, names it assigns
    or takes as parameters are local (unless declared global), so a local variable never pulls
    in a same-named top-level statement such as `result = f(example)`."""
    if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        return _loads([node])
    a = node.args
    outer: list[ast.AST] = [*node.decorator_list, *a.defaults]
    outer += [d for d in a.kw_defaults if d is not None]
    if node.returns is not None:
        outer.append(node.returns)
    params = [*a.posonlyargs, *a.args, *a.kwonlyargs, *(x for x in (a.vararg, a.kwarg) if x)]
    outer += [p.annotation for p in params if p.annotation is not None]
    local = {p.arg for p in params}
    declared_global: set[str] = set()
    for n in ast.walk(ast.Module(body=node.body, type_ignores=[])):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store | ast.Del):
            local.add(n.id)
        elif isinstance(n, _DEFS):
            local.add(n.name)
        elif isinstance(n, ast.Import | ast.ImportFrom):
            local.update((x.asname or x.name).split(".")[0] for x in n.names)
        elif isinstance(n, ast.Global):
            declared_global.update(n.names)
    return _loads(outer) | (_loads(node.body) - (local - declared_global))


def _kept_statements(module: ast.Module) -> list[ast.stmt]:
    keep = (*_DEFS, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.AugAssign)
    return [s for s in module.body if isinstance(s, keep)]


def _defines(module: ast.Module, name: str) -> bool:
    return any(isinstance(s, _DEFS) and s.name == name for s in module.body)


def _first_line(node: ast.stmt) -> int:
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno, *(d.lineno for d in decorators)])


def assemble(blocks: Sequence[str], entry_point: str, prompt_code: str | None = None) -> str | None:
    """The entry point's definition and everything it reaches by name, or None if no block
    defines it. `blocks` must parse; `prompt_code` (from the task prompt) supplies
    lowest-priority helpers and imports."""
    sources = dict(enumerate(blocks))
    modules = {i: ast.parse(b) for i, b in sources.items()}
    if prompt_code is not None and (pm := _parses(prompt_code)) is not None:
        sources[-1], modules[-1] = prompt_code, pm
    defining = [i for i in range(len(blocks)) if _defines(modules[i], entry_point)]
    if not defining:
        return None
    owner = defining[-1]
    # name -> defining statement; the entry point's block wins, then the latest block.
    table: dict[str, _Node] = {}
    for i in [*(b for b in sorted(modules) if b != owner), owner]:
        for s in _kept_statements(modules[i]):
            for name in _bound_names(s):
                table[name] = _Node(i, _first_line(s), s.end_lineno or s.lineno, s)
    kept: dict[tuple[int, int, int], _Node] = {}
    for s in modules[owner].body:  # star imports bind unknown names: keep the owner's
        if isinstance(s, ast.ImportFrom) and any(a.name == "*" for a in s.names):
            end = s.end_lineno or s.lineno
            kept[(owner, s.lineno, end)] = _Node(owner, s.lineno, end, s)
    todo, seen = [entry_point], set()
    while todo:
        name = todo.pop()
        if name in seen or name not in table:
            continue
        seen.add(name)
        n = table[name]
        kept[(n.block, n.start, n.end)] = n
        todo.extend(_used_names(n.node) - seen)

    def rank(n: _Node) -> tuple[int, int, int]:
        return (0 if isinstance(n.node, ast.Import | ast.ImportFrom) else 1, n.block, n.start)

    pieces: list[str] = []
    for n in sorted(kept.values(), key=rank):
        piece = "\n".join(sources[n.block].splitlines()[n.start - 1 : n.end])
        if piece not in pieces:
            pieces.append(piece)
    return "\n".join(pieces) + "\n"


# --- entry points -----------------------------------------------------------------------------


def _fail(failure: CodeFailure, source: Source, n_blocks: int, detail: str) -> CodeExtraction:
    return CodeExtraction(None, failure, source, n_blocks, detail)


def _from_candidates(
    candidates: Sequence[str],
    entry_point: str,
    prompt_code: str | None,
    source: Source,
    n_blocks: int,
) -> CodeExtraction:
    spans = [s for s in (parseable_span(c) for c in candidates) if s is not None and _has_code(s)]
    program = assemble(spans, entry_point, prompt_code) if spans else None
    if program is not None:
        return CodeExtraction(program, None, source, n_blocks)
    defined = re.compile(rf"^\s*(?:async\s+)?def\s+{re.escape(entry_point)}\s*\(", re.M)
    if any(defined.search(c) for c in candidates):
        return _fail("syntax_error", source, n_blocks, f"`{entry_point}` does not parse")
    if spans:
        return _fail("missing_entry_point", source, n_blocks, f"no `def {entry_point}`")
    if any(_ANY_DEF.search(c) for c in candidates):
        return _fail("syntax_error", source, n_blocks, "no definition parses")
    return _fail("no_code", source, n_blocks, "no function definition")


def extract_chat(response: str, entry_point: str, prompt_code: str | None = None) -> CodeExtraction:
    """Program from a chat response (prefill included)."""
    blocks = [textwrap.dedent(b.code) for b in fenced_blocks(response) if b.lang in PYTHON_LANGS]
    if blocks:
        return _from_candidates(blocks, entry_point, prompt_code, "fenced", len(blocks))
    if not response.strip():
        return _fail("no_code", "bare", 0, "empty response")
    return _from_candidates([response], entry_point, prompt_code, "bare", 0)


def extract_completion(
    prompt_text: str, completion: str, entry_point: str, prompt_code: str | None = None
) -> CodeExtraction:
    """Program from a base-model completion of `prompt_text` (EvalPlus: prompt + completion)."""
    if not completion.strip():
        return _fail("no_code", "prompt+completion", 0, "empty completion")
    return _from_candidates(
        [prompt_text + completion], entry_point, prompt_code, "prompt+completion", 0
    )


# The whole_text_last_answer rule's implementation; in its verdict units' fingerprint (D-077).
LAST_COMPLETE_VERSION = "last-complete-1"
_GLUED_FENCE = re.compile(r"^(.*\S)[ \t]*(```[A-Za-z0-9_+-]*)[ \t]*$", re.M)


def unglue_fences(text: str) -> str:
    """Put a fence that ends a non-blank line on a line of its own."""
    return _GLUED_FENCE.sub(lambda m: f"{m.group(1)}\n{m.group(2)}", text)


def _entry_def(entry_point: str) -> re.Pattern[str]:
    return re.compile(rf"^(?:async\s+)?def\s+{re.escape(entry_point)}\s*\(")


def last_complete_function(text: str, entry_point: str, truncated: bool) -> str | None:
    """The last top-level definition of `entry_point` in bare text (decorators included) that
    parses, and that ends before the text does when the text was cut by the budget."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if _entry_def(entry_point).match(line)]
    for s in reversed(starts):
        b = s
        while b > 0 and lines[b - 1].startswith("@"):
            b -= 1
        e = s + 1
        while e < len(lines) and (not lines[e].strip() or lines[e][:1] in " \t"):
            e += 1
        if e == len(lines) and truncated:
            continue  # still being written at the cutoff: a draft
        code = "\n".join(lines[b:e]).rstrip() + "\n"
        if _parses(code) is not None:
            return code
    return None


def extract_last_complete(
    response: str, entry_point: str, prompt_code: str | None = None, truncated: bool = False
) -> CodeExtraction:
    """Program under the whole_text_last_answer rule (D-077; see the module docstring)."""
    response = unglue_fences(response)
    blocks = [b for b in fenced_blocks(response) if b.lang in PYTHON_LANGS]
    if blocks:
        n = len(blocks)
        complete = [textwrap.dedent(b.code) for b in blocks if b.closed]
        valid = [c for c in complete if _has_code(c)]
        if not valid:
            if not complete:
                return _fail("no_code", "fenced", n, "no complete code block")
            return _fail("syntax_error", "fenced", n, "no complete code block parses")
        program = assemble([valid[-1]], entry_point, prompt_code)
        if program is None:
            return _fail("missing_entry_point", "fenced", n,
                         f"the last complete block has no `def {entry_point}`")  # fmt: skip
        return CodeExtraction(program, None, "fenced", n)
    if not response.strip():
        return _fail("no_code", "bare", 0, "empty response")
    fn = last_complete_function(response, entry_point, truncated)
    program = assemble([fn], entry_point, prompt_code) if fn is not None else None
    if program is not None:
        return CodeExtraction(program, None, "bare", 0)
    if any(_entry_def(entry_point).match(line) for line in response.splitlines()):
        return _fail("syntax_error", "bare", 0, f"no complete `{entry_point}` parses")
    if _ANY_DEF.search(response):
        return _fail("missing_entry_point", "bare", 0, f"no `def {entry_point}`")
    return _fail("no_code", "bare", 0, "no function definition")


# The name-tolerant sensitivity (D-080, the author's Q-017 decision): a function whose name
# matches the entry point up to case and underscores ("differ_at_one_bit_pos" for
# "differ_At_One_Bit_Pos"). The primary grade keeps EvalPlus' exact names.
NAME_TOLERANT_VERSION = "name-tolerant-1"
_DEF_NAME = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", re.M)


def _loose(name: str) -> str:
    return name.replace("_", "").lower()


def entry_point_variant(text: str, entry_point: str) -> str | None:
    """The last function name in `text` that equals `entry_point` up to case and underscores
    but not exactly; None if there is none."""
    names = [m.group(1) for m in _DEF_NAME.finditer(unglue_fences(text))]
    hits = [n for n in names if n != entry_point and _loose(n) == _loose(entry_point)]
    return hits[-1] if hits else None


def rename_entry_point(text: str, variant: str, entry_point: str) -> str:
    """`text` with every whole-word use of `variant` (its definition, recursive calls) renamed."""
    return re.sub(rf"\b{re.escape(variant)}\b", entry_point, text)
