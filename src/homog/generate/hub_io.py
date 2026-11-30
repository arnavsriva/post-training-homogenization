"""Hub-facing helpers for generation (I/O edge): revision resolution and the prompt encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from homog.generate.prompting import Message


class PromptEncoder(Protocol):
    has_chat_template: bool
    stop_token_ids: tuple[int, ...]

    def render_chat(self, messages: Sequence[Message]) -> str: ...

    def encode(self, text: str, add_special_tokens: bool) -> list[int]: ...


def resolve_sha(model_id: str, revision: str) -> str:
    """Commit SHA a revision (branch or SHA) points to right now."""
    from huggingface_hub import HfApi

    sha = HfApi().model_info(model_id, revision=revision).sha
    if not sha:
        raise RuntimeError(f"no commit SHA for {model_id}@{revision}")
    return sha


class HFPromptEncoder:
    """The checkpoint's own tokenizer and chat template, at the resolved commit."""

    def __init__(self, model_id: str, revision: str) -> None:
        from transformers import AutoTokenizer, GenerationConfig

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))
        eos: set[int] = set()
        try:
            gen_eos = GenerationConfig.from_pretrained(model_id, revision=revision).eos_token_id
        except OSError:  # no generation_config.json in the repo
            gen_eos = None
        if isinstance(gen_eos, int):
            eos.add(gen_eos)
        elif gen_eos:
            eos.update(int(e) for e in gen_eos)
        if self.tokenizer.eos_token_id is not None:
            eos.add(int(self.tokenizer.eos_token_id))
        # EOS ids from generation_config.json plus the tokenizer's, passed explicitly to every
        # backend so both stop on the same tokens.
        self.stop_token_ids = tuple(sorted(eos))

    def render_chat(self, messages: Sequence[Message]) -> str:
        if not self.has_chat_template:
            raise ValueError("this checkpoint has no chat template; use prompt_format: plain")
        text = self.tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        if not isinstance(text, str):
            raise TypeError("apply_chat_template did not return a string")
        return text

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"])
