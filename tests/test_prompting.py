from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from homog.generate.config import (
    BaseFewshotFormat,
    ChatFormat,
    Shot,
    TaskFormats,
    load_prompt_registry,
)
from homog.generate.prompting import (
    Exemplar,
    Message,
    build_input,
    fewshot_prefix,
    fill,
    resolve_exemplars,
)
from homog.tasks.prompts import Prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = load_prompt_registry(REPO_ROOT / "configs" / "prompts.yaml")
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
    base_fewshot=BaseFewshotFormat(
        template="Problem: {prompt}\nSolution:",
        response_prefix=" ",
        separator="\n\n",
        shot_ids=("s1", "s2"),
        stop=("\nProblem",),
    ),
)
PROMPT = Prompt("p1", "math500", "  1+{1}?  ", split="test")
SHOTS = (Exemplar("2+2?", "\n4\n\n"), Exemplar("3+3?", "6"))


def test_fill_is_verbatim_and_needs_one_placeholder() -> None:
    assert fill("x {prompt} y", "{a} \\boxed{}") == "x {a} \\boxed{} y"
    with pytest.raises(ValueError):
        fill("no placeholder", "x")
    with pytest.raises(ValidationError):
        ChatFormat(user="{prompt} and {prompt}")


def test_base_fewshot_input_is_exemplars_then_query() -> None:
    mi = build_input(PROMPT, FORMATS, "base_fewshot", exemplars=SHOTS)
    assert mi.text == (
        "Problem: 2+2?\nSolution: 4\n\nProblem: 3+3?\nSolution: 6\n\nProblem:   1+{1}?  \nSolution:"
    )
    assert mi.add_special_tokens and mi.assistant_text == "" and mi.n_shots == 2
    assert mi.stop == ("\nProblem",)
    with pytest.raises(ValueError, match="exemplars"):
        build_input(PROMPT, FORMATS, "base_fewshot", exemplars=SHOTS[:1])
    with pytest.raises(ValueError, match="chat format only"):
        build_input(PROMPT, FORMATS, "base_fewshot", "</think>", exemplars=SHOTS)


def test_chat_input_appends_prefill_then_prefix() -> None:
    mi = build_input(PROMPT, FORMATS, "chat", "\n</think>\n", render)
    expected = render([{"role": "user", "content": "Q: 1+{1}?"}]) + "\n</think>\nA:"
    assert mi.text == expected
    assert not mi.add_special_tokens and mi.n_shots == 0
    assert mi.assistant_text == "\n</think>\nA:"
    with pytest.raises(ValueError):
        build_input(PROMPT, FORMATS, "chat")
    with pytest.raises(ValueError, match="base_fewshot format only"):
        build_input(PROMPT, FORMATS, "chat", "", render, SHOTS)


def test_exemplars_come_from_dataset_solutions_or_inline_shots() -> None:
    data = [
        Prompt("s2", "math500", "B", {"solution": "b"}, split="test"),
        Prompt("s1", "math500", "A", {"solution": "a"}, split="test"),
    ]
    assert resolve_exemplars(FORMATS.base_fewshot, data) == (Exemplar("A", "a"), Exemplar("B", "b"))
    with pytest.raises(KeyError, match="s2"):
        resolve_exemplars(FORMATS.base_fewshot, data[1:])
    with pytest.raises(ValueError, match="reference solution"):
        resolve_exemplars(FORMATS.base_fewshot, [*data[1:], Prompt("s2", "m", "B", split="t")])
    inline = BaseFewshotFormat(template="U: {prompt}", shots=(Shot(prompt="hi", response="yo"),))
    assert resolve_exemplars(inline, []) == (Exemplar("hi", "yo"),)
    with pytest.raises(ValidationError):
        BaseFewshotFormat(
            template="{prompt}", shot_ids=("a",), shots=(Shot(prompt="x", response="y"),)
        )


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
def test_repo_code_formats_reproduce_evalplus_prompts(task: str) -> None:
    formats = PROMPTS.get(task)
    code = 'def f(x):\n    """Return x."""\n'
    mi = build_input(Prompt("t", task, code, split="test"), formats, "chat", "", render)
    assert mi.text == evalplus_raw_chat_prompt(code)
    assert "\n```\n" in mi.stop
    # Base models: three exemplars, then EvalPlus' raw prompt to complete.
    shots = tuple(
        Exemplar(f'def g{i}():\n    """Doc."""\n', "\n\n    return 1\n") for i in range(3)
    )
    base = build_input(
        Prompt("t", task, code, split="test"), formats, "base_fewshot", exemplars=shots
    )
    assert base.text.endswith("\n\n" + code) and base.n_shots == 3
    assert base.text.startswith('def g0():\n    """Doc."""\n    return 1\n\ndef g1')


NEXT_PROMPT = {
    "humanevalplus": "def f(x):\n",
    "mbppplus": '"""\nWrite f.\nassert f() == 1\n"""\n',
    "math500": "1+1?",
    "noveltybench": "Hi",
}


@pytest.mark.parametrize("task", sorted(NEXT_PROMPT))
def test_repo_fewshot_format_cuts_a_run_on_into_the_next_problem(task: str) -> None:
    """A base model that keeps going after its answer starts a new exemplar; a stop string
    must fire there."""
    fmt = PROMPTS.get(task).base_fewshot
    assert fmt.n_shots == 3
    run_on = "answer" + fmt.separator + fill(fmt.template, NEXT_PROMPT[task])
    assert any(stop in run_on for stop in fmt.stop)


def test_repo_noveltybench_shots_are_inline() -> None:
    fmt = PROMPTS.get("noveltybench").base_fewshot
    prefix = fewshot_prefix(fmt, resolve_exemplars(fmt, []))
    assert prefix.startswith("User: What is the chemical symbol for gold?\nAssistant: The")
    assert prefix.count("User: ") == 3 and prefix.endswith("gray sky.\n\n")
