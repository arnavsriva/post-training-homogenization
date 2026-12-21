"""Build the exact model input text for one task prompt (pure; the chat renderer is injected)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from homog.generate.config import PLACEHOLDER, BaseFewshotFormat, RawChatFormat, TaskFormats
from homog.models.registry import REASONING_FORMATS, PromptFormat
from homog.tasks.prompts import Prompt

Message = dict[str, str]
ChatRenderer = Callable[[Sequence[Message]], str]  # messages -> text ending in the gen prompt


@dataclass(frozen=True)
class Exemplar:
    prompt: str
    response: str


@dataclass(frozen=True)
class ModelInput:
    text: str  # full input text, including anything appended after the generation prompt
    add_special_tokens: bool  # False when the chat template already wrote special tokens
    assistant_text: str  # appended after the chat generation prompt ("" for base_fewshot)
    stop: tuple[str, ...]
    n_shots: int = 0
    # raw_chat only (D-064): the tag the answer follows, and whether the input itself ends
    # inside an open reasoning block (the template opened one).
    reasoning_close: str | None = None
    reasoning_open: bool = False


def ends_inside(text: str, open_tag: str, close_tag: str) -> bool:
    """Whether `text` ends inside an open block: its last open tag comes after its last close."""
    return text.rfind(open_tag) > text.rfind(close_tag)


def fill(template: str, prompt: str) -> str:
    """Substitute the task text for the single {prompt} placeholder, verbatim."""
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"template must contain {PLACEHOLDER} exactly once")
    return template.replace(PLACEHOLDER, prompt)


def resolve_exemplars(
    fmt: BaseFewshotFormat, task_prompts: Sequence[Prompt]
) -> tuple[Exemplar, ...]:
    """The format's exemplars: inline shots, or dataset prompts with their reference solution."""
    if fmt.shots:
        return tuple(Exemplar(s.prompt, s.response) for s in fmt.shots)
    by_id = {p.id: p for p in task_prompts}
    out = []
    for sid in fmt.shot_ids:
        if sid not in by_id:
            raise KeyError(f"few-shot exemplar {sid!r} is not in the task data")
        p = by_id[sid]
        if "solution" not in p.metadata:
            raise ValueError(f"few-shot exemplar {sid!r} has no reference solution")
        out.append(Exemplar(p.text, p.metadata["solution"]))
    return tuple(out)


def _task_text(prompt: str, strip: bool) -> str:
    return prompt.strip() if strip else prompt


def fewshot_prefix(fmt: BaseFewshotFormat, exemplars: Sequence[Exemplar]) -> str:
    """Every exemplar followed by the separator; the query's filled template comes next."""
    if len(exemplars) != fmt.n_shots:
        raise ValueError(f"format expects {fmt.n_shots} exemplars, got {len(exemplars)}")
    return "".join(
        fill(fmt.template, _task_text(e.prompt, fmt.strip_prompt))
        + fmt.response_prefix
        + e.response.strip("\n")
        + fmt.separator
        for e in exemplars
    )


def query_text(prompt: Prompt, fmt: BaseFewshotFormat) -> str:
    """The end of a base_fewshot input: the query's filled template, which the model continues
    (code verification runs this text followed by the completion)."""
    return fill(fmt.template, _task_text(prompt.text, fmt.strip_prompt))


def build_input(
    prompt: Prompt,
    formats: TaskFormats,
    prompt_format: PromptFormat,
    assistant_prefill: str = "",
    render_chat: ChatRenderer | None = None,
    exemplars: Sequence[Exemplar] = (),
) -> ModelInput:
    if prompt_format == "base_fewshot":
        if assistant_prefill:
            raise ValueError("assistant_prefill applies to the chat format only")
        fmt = formats.base_fewshot
        text = fewshot_prefix(fmt, exemplars) + query_text(prompt, fmt)
        return ModelInput(
            text=text,
            add_special_tokens=True,
            assistant_text="",
            stop=fmt.stop,
            n_shots=len(exemplars),
        )
    if render_chat is None:
        raise ValueError("chat format needs a chat renderer (the checkpoint's chat template)")
    if exemplars:
        raise ValueError("few-shot exemplars apply to the base_fewshot format only")
    if prompt_format in REASONING_FORMATS:
        if assistant_prefill:
            raise ValueError("assistant_prefill applies to the chat format only")
        raw = formats.spec(prompt_format)
        assert isinstance(raw, RawChatFormat)
        rendered = render_chat(
            [{"role": "user", "content": fill(raw.user, _task_text(prompt.text, raw.strip_prompt))}]
        )
        tags = raw.reasoning
        return ModelInput(
            text=rendered,
            add_special_tokens=False,
            assistant_text="",
            stop=raw.stop,
            reasoning_close=tags.close,
            reasoning_open=ends_inside(rendered, tags.open, tags.close),
        )
    chat = formats.chat
    rendered = render_chat(
        [{"role": "user", "content": fill(chat.user, _task_text(prompt.text, chat.strip_prompt))}]
    )
    assistant_text = assistant_prefill + chat.assistant_prefix
    return ModelInput(
        text=rendered + assistant_text,
        add_special_tokens=False,
        assistant_text=assistant_text,
        stop=chat.stop,
    )
