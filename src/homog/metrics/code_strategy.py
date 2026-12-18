"""Structural normalization of Python programs for counting solution strategies (RQ2; D-050).

Two correct programs count as the same strategy when their normalized syntax trees are equal:
the code-clone notion of a Type-2 clone (identical up to identifiers, literals, layout and
comments; Roy, Cordy & Koschke 2009, "Comparison and evaluation of code clone detection
techniques and tools", Sci. Comput. Program. 74(7)), detected by hashing syntax trees as in
Baxter et al. (1998), "Clone detection using abstract syntax trees", ICSM.

Normalization (`normalize_tree`), in order:
  1. Parse with Python's own `ast` (comments and layout are gone at this point).
  2. Drop no-op statements: docstrings and every other bare constant expression (`...`).
  3. Drop imports: a strategy lives in what the code calls, and `import math` versus
     `from math import sqrt` already shows in the calls.
  4. Drop type annotations (argument and return annotations; `x: int = 0` becomes `x = 0`, a
     bare `x: int` is dropped).
  5. Alpha-rename every name the program binds (functions, classes, parameters, assigned and
     loop variables, comprehension targets, `except ... as e`, `global`/`nonlocal` names) to
     `v0, v1, ...` in order of first appearance. Names it does not bind (builtins, modules,
     attributes, keyword-argument names) are kept, so `sorted(...)` and `max(...)` stay
     apart.
  6. Canonicalize literals: a number keeps its type and loses its value (`0`, `0.0`, `0j`),
     strings become `''`, bytes `b''`; `True`, `False` and `None` are kept (they carry
     meaning).
  7. Bodies left empty get a `pass`.

`strategy_hash` hashes `ast.dump` of the result. Pure functions; nothing is executed.
"""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Iterable

STRATEGY_NORMALIZER = "ast-2"  # bump when the normalization changes; part of fingerprints

_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


class _DropNoise(ast.NodeTransformer):
    """Steps 2-4 and 7: docstrings, bare constants, imports and annotations."""

    def _clean_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        kept = [
            s
            for s in body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
            and not isinstance(s, ast.Import | ast.ImportFrom)
            and not (isinstance(s, ast.AnnAssign) and s.value is None)
        ]
        return kept or [ast.Pass()]

    def generic_visit(self, node: ast.AST) -> ast.AST:
        super().generic_visit(node)
        for field in ("body", "orelse", "finalbody"):
            value = getattr(node, field, None)
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                setattr(node, field, self._clean_body(value))
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.annotation = None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.returns = None
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.returns = None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        self.generic_visit(node)
        if node.value is None:
            return node  # removed by _clean_body
        return ast.Assign(targets=[node.target], value=node.value, lineno=node.lineno)


def _bound_names(tree: ast.AST) -> list[str]:
    """Names the program binds, in order of first appearance (source order)."""
    seen: dict[str, None] = {}

    def add(name: str | None) -> None:
        if name is not None:
            seen.setdefault(name, None)

    for node in _source_order(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            add(node.name)
        elif isinstance(node, ast.arg):
            add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            add(node.id)
        elif isinstance(node, ast.ExceptHandler):
            add(node.name)
        elif isinstance(node, ast.Global | ast.Nonlocal):
            for name in node.names:
                add(name)
        elif isinstance(node, ast.MatchAs | ast.MatchStar):
            add(node.name)
        elif isinstance(node, ast.MatchMapping):
            add(node.rest)
    return list(seen)


def _source_order(tree: ast.AST) -> Iterable[ast.AST]:
    """Depth-first, fields in definition order: a stable proxy for source order."""
    stack = [tree]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


class _Rename(ast.NodeTransformer):
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def _new(self, name: str | None) -> str | None:
        return None if name is None else self.mapping.get(name, name)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self.mapping.get(node.id, node.id)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self.mapping.get(node.name, node.name)
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = self.mapping.get(node.name, node.name)
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = self.mapping.get(node.name, node.name)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self.mapping.get(node.arg, node.arg)
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        node.name = self._new(node.name)
        return self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> ast.AST:
        node.names = [self.mapping.get(n, n) for n in node.names]
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.AST:
        node.names = [self.mapping.get(n, n) for n in node.names]
        return node

    def visit_MatchAs(self, node: ast.MatchAs) -> ast.AST:
        node.name = self._new(node.name)
        return self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> ast.AST:
        node.name = self._new(node.name)
        return node

    def visit_MatchMapping(self, node: ast.MatchMapping) -> ast.AST:
        node.rest = self._new(node.rest)
        return self.generic_visit(node)


class _Literals(ast.NodeTransformer):
    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        v = node.value
        if v is None or isinstance(v, bool) or v is Ellipsis:
            return node
        if isinstance(v, int):
            node.value = 0
        elif isinstance(v, float):
            node.value = 0.0
        elif isinstance(v, complex):
            node.value = 0j
        elif isinstance(v, str):
            node.value = ""
        elif isinstance(v, bytes):
            node.value = b""
        node.kind = None
        return node


def strip_noise(source: str) -> ast.Module:
    """Steps 1-4 and 7 only: the program as written, without comments, docstrings, imports or
    annotations. Raises SyntaxError if `source` does not parse."""
    tree = ast.parse(source)
    tree = _DropNoise().visit(tree)
    return ast.fix_missing_locations(tree)


def normalize_tree(source: str) -> ast.Module:
    """The full normalization (steps 1-7). Raises SyntaxError if `source` does not parse."""
    tree = strip_noise(source)
    mapping = {name: f"v{i}" for i, name in enumerate(_bound_names(tree))}
    tree = _Rename(mapping).visit(tree)
    tree = _Literals().visit(tree)
    return ast.fix_missing_locations(tree)


def normalized_source(source: str) -> str:
    """The normalized program as source text (for reading and for the embedding view)."""
    return ast.unparse(normalize_tree(source))


def strategy_hash(source: str) -> str:
    """sha256 (first 16 hex digits) of the normalized tree. Raises SyntaxError."""
    dump = ast.dump(normalize_tree(source), annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dump.encode()).hexdigest()[:16]
