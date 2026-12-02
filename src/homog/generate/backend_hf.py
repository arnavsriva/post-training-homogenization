"""CPU fallback backend: a transformers model with our own sampling loop (D-013, D-033).

`model.generate` is not used: transformers 5.x fills every unset sampling field from the
checkpoint's generation_config.json (`_prepare_generation_config`), which would silently add
e.g. a repetition penalty. This loop applies exactly the requested transforms.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Sequence

import numpy as np
import torch

from homog.generate.entropy import topk_token_stats
from homog.generate.sampling import sampling_probs
from homog.generate.types import GenRequest, GenSample


def first_stop(text: str, stops: Sequence[str]) -> tuple[int, str] | None:
    """(index, stop string) of the earliest stop-string match in `text`, if any."""
    hits = [(i, s) for s in stops if s and (i := text.find(s)) >= 0]
    return min(hits) if hits else None


class HFBackend:
    """transformers on the CPU (or any torch device); used for tests and the smoke path."""

    name = "transformers"

    def __init__(
        self, model_id: str, revision: str, device: str = "cpu", dtype: str = "float32"
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype)
        ).to(self.device)
        self.model.eval()

    def library_versions(self) -> dict[str, str]:
        return {p: importlib.metadata.version(p) for p in ("torch", "transformers")}

    def close(self) -> None:
        del self.model

    def generate(self, requests: Sequence[GenRequest]) -> list[list[GenSample]]:
        return [self._sample(r) for r in requests]

    def _decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)

    @torch.no_grad()
    def _sample(self, req: GenRequest) -> list[GenSample]:
        gen = torch.Generator(device=self.device).manual_seed(req.seed)
        eos = set(req.stop_token_ids)
        n = req.n
        input_ids = torch.tensor([list(req.prompt_token_ids)] * n, device=self.device)
        out = self.model(input_ids=input_ids, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1, :].float()

        tokens: list[list[int]] = [[] for _ in range(n)]
        topk_lps: list[list[list[float]]] = [[] for _ in range(n)]
        sampled_lps: list[list[float]] = [[] for _ in range(n)]
        exact: list[list[float]] = [[] for _ in range(n)]
        done: list[tuple[str, str | int | None, str] | None] = [None] * n

        for _ in range(req.max_tokens):
            raw = torch.log_softmax(logits, dim=-1)  # the model's own distribution (T = 1)
            probs = sampling_probs(logits, req.temperature, req.top_p, req.top_k, req.min_p)
            nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
            ent = -(raw.exp() * raw).nan_to_num(0.0).sum(dim=-1)
            top = torch.topk(raw, req.logprobs_topk, dim=-1).values if req.logprobs_topk else None
            for i in range(n):
                if done[i] is not None:
                    continue
                tok = int(nxt[i])
                tokens[i].append(tok)
                sampled_lps[i].append(float(raw[i, tok]))
                exact[i].append(float(ent[i]))
                if top is not None:
                    topk_lps[i].append(top[i].tolist())
                if tok in eos:
                    done[i] = ("stop", tok, self._decode(tokens[i]))
                    continue
                text = self._decode(tokens[i])
                hit = first_stop(text, req.stop)
                if hit is not None:
                    done[i] = ("stop", hit[1], text[: hit[0]])
            if all(d is not None for d in done):
                break
            out = self.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[:, -1, :].float()

        samples = []
        for i in range(n):
            reason, stop_reason, text = done[i] or ("length", None, self._decode(tokens[i]))
            stats = (
                topk_token_stats(
                    np.array(topk_lps[i], dtype=np.float64).reshape(-1, req.logprobs_topk),
                    np.array(sampled_lps[i]),
                    np.array(exact[i]),
                )
                if req.logprobs_topk
                else None
            )
            samples.append(
                GenSample(
                    text=text,
                    n_tokens=len(tokens[i]),
                    finish_reason=reason,
                    stop_reason=stop_reason,
                    token_stats=stats,
                )
            )
        return samples
