"""pass@k estimator and bootstrap (D-044), and the killable worker pool (D-042)."""

import math
import os
import time
from itertools import combinations

import numpy as np
import pytest

from homog.metrics.passk import bootstrap_pass_at_k, pass_at_k, pass_at_k_matrix
from homog.verify.pool import KillablePool


def _brute_force(n: int, c: int, k: int) -> float:
    """Share of k-subsets of the n samples that contain at least one correct one."""
    samples = [True] * c + [False] * (n - c)
    subsets = list(combinations(range(n), k))
    return sum(any(samples[i] for i in s) for s in subsets) / len(subsets)


@pytest.mark.parametrize(("n", "c"), [(16, 0), (16, 1), (16, 5), (16, 16), (8, 3), (4, 2)])
def test_pass_at_k_matches_the_combinatorial_definition(n: int, c: int) -> None:
    for k in range(1, n + 1):
        expected = 1 - math.comb(n - c, k) / math.comb(n, k)
        assert pass_at_k(n, c, k) == pytest.approx(expected, abs=1e-12)
        if n <= 8:
            assert pass_at_k(n, c, k) == pytest.approx(_brute_force(n, c, k))
    assert pass_at_k(n, c, 1) == pytest.approx(c / n)


def test_pass_at_k_rejects_impossible_inputs() -> None:
    for n, c, k in [(4, 5, 1), (4, -1, 1), (4, 2, 0), (4, 2, 5)]:
        with pytest.raises(ValueError):
            pass_at_k(n, c, k)


def test_bootstrap_is_seeded_brackets_the_estimate_and_collapses_when_constant() -> None:
    rng = np.random.default_rng(0)
    ns = [16] * 200
    cs = list(rng.integers(0, 17, size=200))
    ks = [1, 4, 16]
    a = bootstrap_pass_at_k(ns, cs, ks, n_bootstrap=2000, seed=7)
    assert a == bootstrap_pass_at_k(ns, cs, ks, n_bootstrap=2000, seed=7)
    means = pass_at_k_matrix(ns, cs, ks).mean(axis=0)
    for r, m in zip(a, means, strict=True):
        assert r.estimate == pytest.approx(m)
        assert r.ci_low < r.estimate < r.ci_high and r.n_prompts == 200
    assert a[0].estimate < a[1].estimate < a[2].estimate  # pass@k grows with k
    # Standard error of a mean of 200 prompts: the 95% CI is about +-2 SE wide.
    se = pass_at_k_matrix(ns, cs, [1])[:, 0].std(ddof=1) / np.sqrt(200)
    assert a[0].ci_high - a[0].ci_low == pytest.approx(2 * 1.96 * se, rel=0.15)
    (const,) = bootstrap_pass_at_k([4] * 10, [4] * 10, [2], n_bootstrap=500)
    assert (const.estimate, const.ci_low, const.ci_high) == (1.0, 1.0, 1.0)


def square(x: int) -> int:
    return x * x


def fail_on_three(x: int) -> int:
    if x == 3:
        raise RuntimeError("three")
    return x


def sleep_on_two(x: int) -> int:
    if x == 2:
        time.sleep(60)
    return os.getpid()


def test_pool_runs_items_in_worker_processes_and_inline() -> None:
    with KillablePool(square, workers=2, timeout_s=30) as pool:
        assert [r.value for r in pool.map(list(range(6)))] == [0, 1, 4, 9, 16, 25]
    inline = KillablePool(fail_on_three, workers=0, timeout_s=1)
    results = inline.map([1, 3])
    assert (results[0].value, results[1].value) == (1, None)
    assert results[1].error == "RuntimeError: three"


def test_pool_kills_a_stuck_item_and_keeps_going() -> None:
    with KillablePool(sleep_on_two, workers=1, timeout_s=3) as pool:
        start = time.monotonic()
        results = pool.map([1, 2, 3])
        assert time.monotonic() - start < 20
    assert results[1].error == "timeout" and results[1].value is None
    assert results[0].value is not None and results[2].value is not None
    assert results[0].value != results[2].value  # the stuck worker was replaced
    assert results[0].value != os.getpid()
