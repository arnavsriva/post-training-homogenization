"""Pure diversity metrics (D-046), code strategy normalization (D-050) and answer stripping."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from homog.metrics.code_strategy import normalized_source, strategy_hash
from homog.metrics.diversity import (
    CountSummary,
    agglomerative_labels,
    canonical_labels,
    compression_ratio,
    distinct_n,
    greedy_partition,
    mean_pairwise_cosine_distance,
    pos_compression_ratio,
    pos_distinct_n,
    self_bleu,
    tokenize,
    vendi_score,
)
from homog.metrics.math_strategy import strip_final_answer


def unit(rows: list[list[float]]) -> np.ndarray:
    a = np.array(rows, dtype=float)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


TEXTS = [
    "The cat sat on the mat and looked at the bird outside.",
    "A storm rolled over the hills; farmers hurried their sheep home.",
    "Quantum computers use qubits, which can hold superpositions of states.",
    "My grandmother's recipe calls for cinnamon, nutmeg and a pinch of salt.",
]


# --- identical samples give minimum diversity -------------------------------------------------


def test_identical_samples_give_minimum_diversity() -> None:
    same = [TEXTS[0]] * 4
    emb_same = unit([[0.3, 0.4, 0.5]] * 4)
    assert vendi_score(emb_same) == pytest.approx(1.0)
    assert mean_pairwise_cosine_distance(emb_same) == pytest.approx(0.0, abs=1e-12)
    for n in (1, 2, 3):
        assert distinct_n(same, n) == pytest.approx(distinct_n(TEXTS[:1], n) / 4)
        assert distinct_n(same, n) < distinct_n(TEXTS, n)
    assert self_bleu(same) == pytest.approx(1.0)
    assert self_bleu(TEXTS) < 0.2
    assert compression_ratio(same) > compression_ratio(TEXTS)
    tags = [["DT", "NN", "VBD", "IN", "DT", "NN", "."]]
    assert pos_compression_ratio(tags * 4) > pos_compression_ratio(
        [tags[0], ["PRP", "VBZ", "JJ"], ["NNS", "VBP", "RB", "."], ["UH", ","]]
    )
    assert pos_distinct_n(tags * 4, 6) == pytest.approx(pos_distinct_n(tags, 6) / 4)
    labels = agglomerative_labels(emb_same, 0.05)
    assert labels == [0, 0, 0, 0]
    assert CountSummary.of(labels) == CountSummary(4, 1, 0.25, 0.0)
    assert greedy_partition(4, lambda i, heads: [True] * len(heads)) == [0, 0, 0, 0]


def test_orthogonal_samples_give_maximum_semantic_diversity() -> None:
    emb = np.eye(4)
    assert vendi_score(emb) == pytest.approx(4.0)
    assert mean_pairwise_cosine_distance(emb) == pytest.approx(1.0)
    assert agglomerative_labels(emb, 0.5) == [0, 1, 2, 3]


def test_undefined_inputs_give_none() -> None:
    assert vendi_score(np.zeros((0, 3))) is None
    assert mean_pairwise_cosine_distance(unit([[1.0, 0.0]])) is None
    assert distinct_n(["", ""], 1) is None
    assert self_bleu(["only one", ""]) is None
    assert compression_ratio([""]) is None
    assert CountSummary.of([]) == CountSummary(0, 0, None, None)
    assert CountSummary.of([0]) == CountSummary(1, 1, None, None)


def test_distinct_n_divides_by_total_tokens_like_li_et_al() -> None:
    # tokens: a b a b | a b c -> 7 tokens; unigrams {a,b,c}; bigrams {ab, ba, bc}
    assert tokenize("a b, c.") == ["a", "b", ",", "c", "."]
    assert distinct_n(["a b a b", "a b c"], 1) == pytest.approx(3 / 7)
    assert distinct_n(["a b a b", "a b c"], 2) == pytest.approx(3 / 7)
    # n-grams never cross sample boundaries: "b a" exists only inside sample 1
    assert distinct_n(["a b", "a b"], 2) == pytest.approx(1 / 4)


def test_vendi_counts_effective_clusters() -> None:
    emb = unit([[1, 0], [1, 0], [0, 1], [0, 1]])
    assert vendi_score(emb) == pytest.approx(2.0)


def test_agglomerative_average_linkage_by_hand() -> None:
    # three points near e1, one near e2: two clusters at a threshold between the groups
    emb = unit([[1, 0.05], [1, -0.05], [1, 0.0], [0.02, 1]])
    assert agglomerative_labels(emb, 0.01) == [0, 0, 0, 1]
    assert agglomerative_labels(emb, 0.0) == [0, 1, 2, 3]
    assert agglomerative_labels(emb, 2.0) == [0, 0, 0, 0]


def test_count_summary_pair_diff_is_unbiased_gini_simpson() -> None:
    s = CountSummary.of(canonical_labels(["x", "x", "y", "z"]))
    # pairs: 6; same-group pairs: 1 (the two x) -> 5/6 differ
    assert (s.n_distinct, s.ratio, s.pair_diff) == (3, 0.75, pytest.approx(5 / 6))


def test_greedy_partition_takes_the_first_matching_head() -> None:
    texts = ["a1", "b1", "a2", "b2", "c1"]

    def matches(i: int, heads: list[int]) -> list[bool]:
        return [texts[h][0] == texts[i][0] for h in heads]

    assert greedy_partition(len(texts), matches) == [0, 1, 0, 1, 2]
    # an item matching two heads joins the first one
    assert greedy_partition(3, lambda i, heads: [True] * len(heads) if i == 2 else [False]) == [
        0,
        1,
        0,
    ]


# --- code strategies ---------------------------------------------------------------------------

LOOP = """
def sum_to_n(n):
    total = 0
    for i in range(1, n + 1):
        total += i
    return total
"""
LOOP_RENAMED = '''
from typing import List

def sum_to_n(limit: int) -> int:
    """Add the numbers 1..limit."""
    acc = 0  # running total
    for k in range(1, limit + 1):
        acc += k
    return acc
'''
LOOP_OTHER_LITERALS = """
def sum_to_n(n):
    total = 5
    for i in range(0, n + 2):
        total += i
    return total
"""
RECURSION = """
def sum_to_n(n):
    if n <= 0:
        return 0
    return n + sum_to_n(n - 1)
"""
CLOSED_FORM = """
def sum_to_n(n):
    return n * (n + 1) // 2
"""
BUILTIN = """
def sum_to_n(n):
    return sum(range(1, n + 1))
"""
HELPER = """
def _step(a, b):
    return a + b

def sum_to_n(n):
    total = 0
    for i in range(1, n + 1):
        total = _step(total, i)
    return total
"""


def test_different_algorithms_are_distinct_strategies() -> None:
    hashes = {strategy_hash(src) for src in (LOOP, RECURSION, CLOSED_FORM, BUILTIN, HELPER)}
    assert len(hashes) == 5


def test_renamed_commented_and_literal_variants_are_the_same_strategy() -> None:
    assert strategy_hash(LOOP_RENAMED) == strategy_hash(LOOP)
    assert strategy_hash(LOOP_OTHER_LITERALS) == strategy_hash(LOOP)
    assert normalized_source(LOOP_RENAMED) == normalized_source(LOOP)
    labels = canonical_labels(
        [strategy_hash(s) for s in (LOOP, LOOP_RENAMED, RECURSION, CLOSED_FORM, LOOP)]
    )
    assert CountSummary.of(labels) == CountSummary(5, 3, 0.6, pytest.approx(1 - 6 / 20))


def test_normalization_keeps_builtins_attributes_and_semantic_constants() -> None:
    a = "def f(xs):\n    return sorted(xs, reverse=True)[0]\n"
    b = "def f(xs):\n    return sorted(xs, reverse=False)[0]\n"
    c = "def f(xs):\n    return max(xs)\n"
    d = "def f(values):\n    values.sort()\n    return values[-1]\n"
    assert len({strategy_hash(s) for s in (a, b, c, d)}) == 4
    assert "sorted" in normalized_source(a) and "v0" in normalized_source(a)


def test_scopes_globals_and_unparseable_code() -> None:
    src = (
        "def f(n):\n    seen = set()\n    def g(x):\n        nonlocal n\n        return x in seen\n"
        "    try:\n        return [g(i) for i in range(n)]\n    except ValueError as e:\n"
        "        raise e\n"
    )
    out = normalized_source(src)
    assert "seen" not in out and "nonlocal" in out and "except ValueError as" in out
    with pytest.raises(SyntaxError):
        strategy_hash("def f(:\n    pass")


def test_docstring_only_body_becomes_pass() -> None:
    assert strategy_hash('def f():\n    """doc"""\n') == strategy_hash("def g():\n    pass\n")


# --- math answer stripping ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("So $x = 5$. The answer is $\\boxed{5}$.", "So $x = 5$."),
        ("Thus the sum is $\\boxed{\\frac{7}{8}}$ overall.", "Thus the sum is  overall."),
        ("We get 9.\nFinal answer: 9\n", "We get 9."),
        ("Reasoning first.\nThe final answer is 12.", "Reasoning first."),
        ("cut off at \\boxed{12", "cut off at"),
        ("no answer statement here", "no answer statement here"),
    ],
)
def test_strip_final_answer(text: str, expected: str) -> None:
    assert strip_final_answer(text) == expected


def test_pairwise_metrics_are_symmetric_in_sample_order() -> None:
    rng = np.random.default_rng(0)
    emb = unit(rng.normal(size=(6, 5)).tolist())
    for perm in itertools.islice(itertools.permutations(range(6)), 5):
        p = list(perm)
        assert vendi_score(emb[p]) == pytest.approx(vendi_score(emb))
        assert mean_pairwise_cosine_distance(emb[p]) == pytest.approx(
            mean_pairwise_cosine_distance(emb)
        )
    assert self_bleu(TEXTS[::-1]) == pytest.approx(self_bleu(TEXTS))
