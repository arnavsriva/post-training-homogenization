"""Sampling transforms for the CPU backend, in vLLM 0.34's order (D-033).

vLLM's GPU sampler applies temperature, then min_p, then top_k / top_p
(vllm/v1/worker/gpu/sample/sampler.py @ v0.34.0). The top-p rule matches vLLM's: sort
ascending, drop tokens whose cumulative probability is <= 1 - top_p, always keep the most
likely token. CPU samples are not expected to be bit-identical to vLLM's.
"""

from __future__ import annotations

import torch


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive (greedy decoding is not used)")
    return logits / temperature


def apply_min_p(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    if min_p <= 0.0:
        return logits
    probs = torch.softmax(logits, dim=-1)
    threshold = probs.max(dim=-1, keepdim=True).values * min_p
    return logits.masked_fill(probs < threshold, float("-inf"))


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, dim=-1, descending=False)
    cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    drop = cum <= 1.0 - top_p
    drop[..., -1] = False  # always keep the most likely token
    mask = torch.zeros_like(drop).scatter(-1, order, drop)
    return logits.masked_fill(mask, float("-inf"))


def sampling_probs(
    logits: torch.Tensor, temperature: float, top_p: float, top_k: int, min_p: float
) -> torch.Tensor:
    """Probabilities to sample from, given raw logits of shape (batch, vocab)."""
    x = apply_temperature(logits.float(), temperature)
    x = apply_min_p(x, min_p)
    x = apply_top_k(x, top_k)
    x = apply_top_p(x, top_p)
    return torch.softmax(x, dim=-1)
