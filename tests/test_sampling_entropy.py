import math
from dataclasses import dataclass

import pytest
import torch

from homog.generate.backend_hf import first_stop
from homog.generate.backend_vllm import convert_completion, position_logprobs
from homog.generate.entropy import summarize, topk_entropy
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


def test_topk_entropy_is_exact_for_full_support_and_a_lower_bound_otherwise() -> None:
    lps = [math.log(p) for p in (0.5, 0.3, 0.15, 0.05)]
    exact = -sum(math.exp(lp) * lp for lp in lps)
    h, tail = topk_entropy(lps)
    assert h == pytest.approx(exact) and tail == pytest.approx(0.0, abs=1e-12)
    h2, tail2 = topk_entropy(lps[:2])
    assert h2 < exact and tail2 == pytest.approx(0.2)
    assert topk_entropy([0.0, -math.inf]) == (0.0, 0.0)


def test_summarize() -> None:
    s = summarize([[math.log(0.5), math.log(0.5)]] * 3, 2, [-0.5, -0.7, -0.6], [0.7, 0.7, 0.7])
    assert s.n_positions == 3 and s.mean == pytest.approx(math.log(2))
    assert s.sampled_logprob_sum == pytest.approx(-1.8) and s.exact_mean == pytest.approx(0.7)
    assert summarize([], 20).mean is None
    with pytest.raises(ValueError):
        summarize([[0.0]], 1, [0.0, 0.0])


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
    c = FakeCompletion("out", [7, 1], [pos0, pos1], "stop", "\n```\n")
    s = convert_completion(c, 2)
    assert (s.text, s.n_tokens, s.finish_reason, s.stop_reason) == ("out", 2, "stop", "\n```\n")
    assert s.entropy is not None and s.entropy.n_positions == 2
    assert s.entropy.sampled_logprob_sum == pytest.approx(math.log(0.01) + math.log(0.9))
    assert s.entropy.tail_mass_mean == pytest.approx((0.1 + 0.05) / 2)
    assert convert_completion(c, 0).entropy is None
    with pytest.raises(ValueError):
        convert_completion(FakeCompletion("x", [9], [pos1], "length", None), 2)
    with pytest.raises(ValueError):
        convert_completion(FakeCompletion("x", [1, 1], [pos1], "length", None), 2)
