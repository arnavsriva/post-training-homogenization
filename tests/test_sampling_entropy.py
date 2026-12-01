import math
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from homog.generate.backend_hf import first_stop
from homog.generate.backend_vllm import convert_completion, position_logprobs
from homog.generate.entropy import TokenStats, summarize, topk_token_stats
from homog.generate.sampling import sampling_probs

PROBS = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
LOGITS = PROBS.log()


def test_native_is_the_raw_softmax() -> None:
    torch.testing.assert_close(sampling_probs(LOGITS, 1.0, 1.0, 0, 0.0), PROBS)


def test_temperature() -> None:
    torch.testing.assert_close(
        sampling_probs(LOGITS, 0.5, 1.0, 0, 0.0), torch.softmax(LOGITS / 0.5, -1)
    )
    with pytest.raises(ValueError):
        sampling_probs(LOGITS, 0.0, 1.0, 0, 0.0)


def test_top_p_keeps_smallest_set_reaching_p() -> None:
    torch.testing.assert_close(
        sampling_probs(LOGITS, 1.0, 0.75, 0, 0.0), torch.tensor([[0.625, 0.375, 0.0, 0.0]])
    )
    tiny = sampling_probs(LOGITS, 1.0, 1e-6, 0, 0.0)
    torch.testing.assert_close(tiny, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))


def test_min_p_and_top_k() -> None:
    torch.testing.assert_close(
        sampling_probs(LOGITS, 1.0, 1.0, 0, 0.5), torch.tensor([[0.625, 0.375, 0.0, 0.0]])
    )
    torch.testing.assert_close(
        sampling_probs(LOGITS, 1.0, 1.0, 2, 0.0), torch.tensor([[0.625, 0.375, 0.0, 0.0]])
    )


def test_rows_are_independent() -> None:
    logits = torch.stack([LOGITS[0], LOGITS[0].flip(0)])
    out = sampling_probs(logits, 1.0, 0.75, 0, 0.0)
    torch.testing.assert_close(out.sum(-1), torch.ones(2))
    torch.testing.assert_close(out[1], out[0].flip(0))


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def test_renormalized_topk_entropy_matches_its_definition() -> None:
    full = np.array([0.5, 0.3, 0.15, 0.05])
    st = topk_token_stats(np.log(full)[None, :], np.array([math.log(0.5)]))
    assert st.entropy[0] == pytest.approx(_entropy(full))  # full support: exact
    assert st.tail_mass[0] == pytest.approx(0.0, abs=1e-12)
    top2 = topk_token_stats(np.log(full[:2])[None, :], np.array([0.0]))
    q = full[:2] / full[:2].sum()
    assert top2.entropy[0] == pytest.approx(_entropy(q))  # renormalized, not truncated
    assert top2.tail_mass[0] == pytest.approx(0.2)
    # The truncated entropy -sum p log p over the top-k is a lower bound on the exact entropy.
    assert top2.truncated_entropy[0] == pytest.approx(_entropy(full[:2]))
    assert top2.truncated_entropy[0] < _entropy(full)
    # Uniform top-k gives log k however much mass sits in the tail; -inf entries are absent.
    flat = topk_token_stats(np.log(np.full((1, 20), 0.01)), np.zeros(1))
    assert flat.entropy[0] == pytest.approx(math.log(20)) and flat.tail_mass[0] == pytest.approx(
        0.8
    )
    padded = topk_token_stats(np.array([[math.log(0.6), math.log(0.4), -math.inf]]), np.zeros(1))
    assert padded.entropy[0] == pytest.approx(_entropy(np.array([0.6, 0.4])))


def test_exact_entropy_decomposes_through_the_renormalized_value() -> None:
    """H = h(M) + M H~ + (1 - M) H_tail, the identity the approximation note relies on."""
    rng = np.random.default_rng(0)
    p = np.sort(rng.dirichlet(np.full(200, 0.3)))[::-1]
    k = 20
    st = topk_token_stats(np.log(p[:k])[None, :], np.zeros(1))
    m = 1 - st.tail_mass[0]
    tail = p[k:] / p[k:].sum()
    binary = -m * math.log(m) - (1 - m) * math.log(1 - m)
    assert _entropy(p) == pytest.approx(binary + m * st.entropy[0] + (1 - m) * _entropy(tail))


def test_summary_reports_threshold_share_and_bounds() -> None:
    lp = np.log(np.array([[0.5, 0.5], [0.99, 0.01], [0.5, 0.5]]))
    st = topk_token_stats(lp, np.array([-0.5, -0.7, -0.6]), np.array([0.7, 0.1, 0.7]))
    s = summarize(st, topk=2, threshold=0.5)
    assert s.n_positions == 3 and s.threshold == 0.5
    assert s.mean == pytest.approx((2 * math.log(2) + _entropy(np.array([0.99, 0.01]))) / 3)
    assert s.share_above_threshold == pytest.approx(2 / 3)
    assert s.sampled_logprob_sum == pytest.approx(-1.8) and s.exact_mean == pytest.approx(0.5)
    assert s.tail_mass_mean == pytest.approx(0.0, abs=1e-12)
    empty = summarize(topk_token_stats(np.zeros((0, 2)), np.zeros(0)), 2, 1.0)
    assert empty.mean is None and empty.share_above_threshold is None
    with pytest.raises(ValueError):
        TokenStats(np.zeros(2), np.zeros(2), np.zeros(3))


def test_first_stop_finds_the_earliest_match() -> None:
    assert first_stop("abc\n```\nmore\nprint(", ["\nprint(", "\n```\n"]) == (3, "\n```\n")
    assert first_stop("abc", ["x", ""]) is None


@dataclass
class FakeLogprob:
    logprob: float
    rank: int | None


@dataclass
class FakeCompletion:
    text: str
    token_ids: list[int]
    logprobs: list[dict[int, FakeLogprob]] | None
    finish_reason: str
    stop_reason: str | int | None


def test_vllm_conversion_uses_ranked_topk_and_sampled_token() -> None:
    # Position 0 sampled token 7 at rank 5 (outside top-2); position 1 sampled token 1.
    pos0 = {1: FakeLogprob(math.log(0.6), 1), 2: FakeLogprob(math.log(0.3), 2)}
    pos0[7] = FakeLogprob(math.log(0.01), 5)
    pos1 = {1: FakeLogprob(math.log(0.9), 1), 3: FakeLogprob(math.log(0.05), 2)}
    assert position_logprobs(pos0, 7, 2) == ([math.log(0.6), math.log(0.3)], math.log(0.01))
    assert position_logprobs(pos1, 1, 3)[0][2] == -math.inf  # padded to k
    c = FakeCompletion("out", [7, 1], [pos0, pos1], "stop", "\n```\n")
    s = convert_completion(c, 2)
    assert (s.text, s.n_tokens, s.finish_reason, s.stop_reason) == ("out", 2, "stop", "\n```\n")
    st = s.token_stats
    assert st is not None and st.n_positions == 2
    np.testing.assert_allclose(st.sampled_logprob, [math.log(0.01), math.log(0.9)])
    np.testing.assert_allclose(st.tail_mass, [0.1, 0.05])
    assert st.entropy[0] == pytest.approx(_entropy(np.array([2 / 3, 1 / 3])))
    assert convert_completion(c, 0).token_stats is None
    with pytest.raises(ValueError):
        convert_completion(FakeCompletion("x", [9], [pos1], "length", None), 2)
    with pytest.raises(ValueError):
        convert_completion(FakeCompletion("x", [1, 1], [pos1], "length", None), 2)
