from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from homog.generate.config import ChatFormat, PlainFormat, TaskFormats, load_prompt_registry
from homog.generate.prompting import Message, build_input, fill
from homog.tasks.prompts import TaskPrompt

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALPLUS_INSTRUCTION = (
    "Please provide a self-contained Python script that solves the following problem in a "
    "markdown code block:"
)
EVALPLUS_RESPONSE = (
    "Below is a Python script with a self-contained function that solves the problem and "
    "passes corresponding tests:"
)


def chatml(messages: Sequence[Message], add_generation_prompt: bool) -> str:
    """A ChatML-style template, like Qwen's and Olmo's."""
    out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def render(messages: Sequence[Message]) -> str:
    return chatml(messages, add_generation_prompt=True)


FORMATS = TaskFormats(
    chat=ChatFormat(user="Q: {prompt}", assistant_prefix="A:", strip_prompt=True, stop=("\nQ",)),
    plain=PlainFormat(template="Problem: {prompt}\nSolution:", stop=("\nProblem",)),
)
PROMPT = TaskPrompt("math500", "test", "p1", "  1+{1}?  ")


def test_fill_is_verbatim_and_needs_one_placeholder() -> None:
    assert fill("x {prompt} y", "{a} \\boxed{}") == "x {a} \\boxed{} y"
    with pytest.raises(ValueError):
        fill("no placeholder", "x")
    with pytest.raises(ValidationError):
        ChatFormat(user="{prompt} and {prompt}")


def test_plain_input() -> None:
    mi = build_input(PROMPT, FORMATS, "plain")
    assert mi.text == "Problem:   1+{1}?  \nSolution:"
    assert mi.add_special_tokens and mi.assistant_text == "" and mi.stop == ("\nProblem",)
    with pytest.raises(ValueError):
        build_input(PROMPT, FORMATS, "plain", assistant_prefill="</think>")


def test_chat_input_appends_prefill_then_prefix() -> None:
    mi = build_input(PROMPT, FORMATS, "chat", "\n</think>\n", render)
    expected = render([{"role": "user", "content": "Q: 1+{1}?"}]) + "\n</think>\nA:"
    assert mi.text == expected
    assert not mi.add_special_tokens
    assert mi.assistant_text == "\n</think>\nA:"
    with pytest.raises(ValueError):
        build_input(PROMPT, FORMATS, "chat")


def evalplus_raw_chat_prompt(task_prompt: str) -> str:
    """EvalPlus' make_raw_chat_prompt (evalplus/provider/utility.py @ 26d6d00bb1fd)."""
    splitter = "-[[]]-this-is-really-our-highest-priority-[[]]-"
    user = f"{EVALPLUS_INSTRUCTION}\n```\n{task_prompt.strip()}\n```\n"
    response = f"{EVALPLUS_RESPONSE}\n```python\n{splitter}\n```\n"
    rendered = chatml(
        [{"role": "user", "content": user}, {"role": "assistant", "content": response}],
        add_generation_prompt=False,
    )
    return rendered.split(splitter)[0]


@pytest.mark.parametrize("task", ["humanevalplus", "mbppplus"])
def test_repo_code_formats_reproduce_evalplus_chat_prompts(task: str) -> None:
    formats = load_prompt_registry(REPO_ROOT / "configs" / "prompts.yaml").get(task)
    code = 'def f(x):\n    """Return x."""\n'
    mi = build_input(TaskPrompt(task, "test", "t", code), formats, "chat", "", render)
    assert mi.text == evalplus_raw_chat_prompt(code)
    assert "\n```\n" in mi.stop
    plain = build_input(TaskPrompt(task, "test", "t", code), formats, "plain")
    assert plain.text == code  # base models complete the raw prompt, as in EvalPlus
