"""Build the exact model input text for one task prompt (pure; the chat renderer is injected)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from homog.generate.config import PLACEHOLDER, TaskFormats
from homog.models.registry import PromptFormat
from homog.tasks.prompts import TaskPrompt

Message = dict[str, str]
ChatRenderer = Callable[[Sequence[Message]], str]  # messages -> text ending in the gen prompt


@dataclass(frozen=True)
class ModelInput:
    text: str  # full input text, including anything appended after the generation prompt
    add_special_tokens: bool  # False when the chat template already wrote special tokens
    assistant_text: str  # what was appended after the chat generation prompt ("" for plain)
    stop: tuple[str, ...]


def fill(template: str, prompt: str) -> str:
    """Substitute the task text for the single {prompt} placeholder, verbatim."""
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"template must contain {PLACEHOLDER} exactly once")
    return template.replace(PLACEHOLDER, prompt)


def build_input(
    prompt: TaskPrompt,
    formats: TaskFormats,
    prompt_format: PromptFormat,
    assistant_prefill: str = "",
    render_chat: ChatRenderer | None = None,
) -> ModelInput:
    if prompt_format == "plain":
        if assistant_prefill:
            raise ValueError("assistant_prefill applies to chat-format checkpoints only")
        fmt = formats.plain
        text = prompt.prompt.strip() if fmt.strip_prompt else prompt.prompt
        return ModelInput(
            text=fill(fmt.template, text),
            add_special_tokens=True,
            assistant_text="",
            stop=fmt.stop,
        )
    if render_chat is None:
        raise ValueError("chat format needs a chat renderer (the checkpoint's chat template)")
    chat = formats.chat
    task_text = prompt.prompt.strip() if chat.strip_prompt else prompt.prompt
    rendered = render_chat([{"role": "user", "content": fill(chat.user, task_text)}])
    assistant_text = assistant_prefill + chat.assistant_prefix
    return ModelInput(
        text=rendered + assistant_text,
        add_special_tokens=False,
        assistant_text=assistant_text,
        stop=chat.stop,
    )
