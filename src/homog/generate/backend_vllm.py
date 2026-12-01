"""GPU backend: vLLM 0.34 in bf16, never quantized (D-012).

API checked against the vLLM v0.34.0 source (D-034): `LLM(..., logprobs_mode="raw_logprobs")`
returns log-probs of the raw model distribution, before temperature and top-p; each position
holds the top-k entries (ranks 1..k) plus the sampled token. The conversion from vLLM output
objects to `GenSample` is a pure function so it is tested offline with stand-in objects.
"""

from __future__ import annotations

import gc
import importlib.metadata
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from homog.generate.config import VllmOptions
from homog.generate.entropy import topk_token_stats
from homog.generate.types import GenRequest, GenSample


def position_logprobs(
    position: Mapping[int, Any], sampled_token: int, topk: int
) -> tuple[list[float], float]:
    """(top-k log-probs in rank order, padded with -inf to k; sampled token's log-prob)."""
    ranked = sorted(
        (lp for lp in position.values() if lp.rank is not None and lp.rank <= topk),
        key=lambda lp: lp.rank,
    )
    if sampled_token not in position:
        raise ValueError("vLLM logprobs lack the sampled token")
    values = [float(lp.logprob) for lp in ranked][:topk]
    values += [-np.inf] * (topk - len(values))
    return values, float(position[sampled_token].logprob)


def convert_completion(completion: Any, topk: int) -> GenSample:
    """vLLM CompletionOutput -> GenSample."""
    token_ids = list(completion.token_ids)
    stats = None
    if topk:
        if completion.logprobs is None:
            raise ValueError("requested logprobs but vLLM returned none")
        positions = list(completion.logprobs)
        if len(positions) != len(token_ids):
            raise ValueError("one logprob entry per generated token expected")
        pairs = [position_logprobs(p, t, topk) for p, t in zip(positions, token_ids, strict=True)]
        stats = topk_token_stats(
            np.array([p[0] for p in pairs], dtype=np.float64).reshape(-1, topk),
            np.array([p[1] for p in pairs], dtype=np.float64),
        )
    return GenSample(
        text=completion.text,
        n_tokens=len(token_ids),
        finish_reason=str(completion.finish_reason),
        stop_reason=completion.stop_reason,
        token_stats=stats,
    )


class VLLMBackend:
    name = "vllm"

    def __init__(
        self,
        model_id: str,
        revision: str,
        options: VllmOptions,
        max_model_len: int,
        seed: int,
        max_logprobs: int,
    ) -> None:
        from vllm import LLM

        kwargs: dict[str, Any] = {
            "model": model_id,
            "revision": revision,
            "tokenizer_revision": revision,
            "dtype": options.dtype,
            "quantization": None,
            "seed": seed,
            "gpu_memory_utilization": options.gpu_memory_utilization,
            "enforce_eager": options.enforce_eager,
            "max_model_len": max_model_len,
            "max_logprobs": max(max_logprobs, 1),
            "logprobs_mode": "raw_logprobs",
        }
        if options.max_num_seqs is not None:
            kwargs["max_num_seqs"] = options.max_num_seqs
        self.llm = LLM(**kwargs)

    def library_versions(self) -> dict[str, str]:
        return {p: importlib.metadata.version(p) for p in ("torch", "transformers", "vllm")}

    def close(self) -> None:
        # Each vLLM model runs in its own process (homog.generate.cli), so exiting frees
        # the GPU; this only drops references for in-process use.
        del self.llm
        gc.collect()

    def generate(self, requests: Sequence[GenRequest]) -> list[list[GenSample]]:
        from vllm import SamplingParams, TokensPrompt

        prompts = [TokensPrompt(prompt_token_ids=list(r.prompt_token_ids)) for r in requests]
        params = [
            SamplingParams(
                n=r.n,
                temperature=r.temperature,
                top_p=r.top_p,
                top_k=r.top_k,
                min_p=r.min_p,
                seed=r.seed,
                max_tokens=r.max_tokens,
                stop=list(r.stop) or None,
                stop_token_ids=list(r.stop_token_ids) or None,
                logprobs=r.logprobs_topk or None,
            )
            for r in requests
        ]
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        if len(outputs) != len(requests):
            raise RuntimeError("vLLM returned a different number of outputs than requests")
        results = []
        for out, req in zip(outputs, requests, strict=True):
            samples = [convert_completion(c, req.logprobs_topk) for c in out.outputs]
            if len(samples) != req.n:
                raise RuntimeError(f"expected {req.n} samples, got {len(samples)}")
            results.append(samples)
        return results
