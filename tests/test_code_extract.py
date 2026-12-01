"""Code extraction from chat responses and base-model completions (pure; D-041)."""

from homog.verify.code_extract import (
    extract_chat,
    extract_completion,
    fenced_blocks,
    parseable_span,
)

PREFILL = (
    "Below is a Python script with a self-contained function that solves the problem and "
    "passes corresponding tests:\n```python\n"
)
HE_PROMPT = (
    "from typing import List\n\n\n"
    "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
    '    """ Check if any two numbers are closer than threshold. """\n'
)
EP = "has_close_elements"
BODY = (
    "    for i, a in enumerate(numbers):\n"
    "        for b in numbers[i + 1:]:\n"
    "            if abs(a - b) < threshold:\n"
    "                return True\n"
    "    return False\n"
)
SOLUTION = "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n" + BODY


def test_fenced_blocks_handle_languages_unclosed_blocks_and_indentation() -> None:
    text = "intro\n```python\na = 1\n```\nmid\n```bash\nls\n```\n  ```\nb = 2\n  ```\n```py\nc = 3"
    blocks = fenced_blocks(text)
    assert [(b.lang, b.code, b.closed) for b in blocks] == [
        ("python", "a = 1\n", True),
        ("bash", "ls\n", True),
        ("", "b = 2\n", True),
        ("py", "c = 3\n", False),
    ]


def test_chat_prefill_block_cut_by_the_stop_string() -> None:
    # The EvalPlus prefill opens the fence; generation stops before the closing fence.
    r = extract_chat(PREFILL + SOLUTION, EP, HE_PROMPT)
    assert (r.failure, r.source, r.n_blocks) == (None, "fenced", 1)
    # `List` comes from the task prompt, since the response uses it without importing it.
    assert r.program == "from typing import List\n" + SOLUTION


def test_chat_drops_example_calls_but_keeps_reachable_helpers_across_blocks() -> None:
    response = (
        "Here is a helper:\n```python\nimport math\nSCALE = 2\n\n"
        "def helper(x):\n    return math.sqrt(x) * SCALE\n```\n"
        "And the solution:\n```python\n@staticmethod_like\ndef f(x):\n    result = helper(x)\n"
        "    return result\n\nresult = f(4)\nprint(result)\nassert f(4) == 4\n"
        'if __name__ == "__main__":\n    print(f(9))\n```\n'
        "Run it:\n```bash\npython f.py\n```\n"
        "```python\ndef staticmethod_like(fn):\n    return fn\n```"
    )
    r = extract_chat(response, "f")
    assert r.failure is None and r.n_blocks == 3
    assert r.program == (
        "import math\nSCALE = 2\ndef helper(x):\n    return math.sqrt(x) * SCALE\n"
        "@staticmethod_like\ndef f(x):\n    result = helper(x)\n    return result\n"
        "def staticmethod_like(fn):\n    return fn\n"
    )


def test_the_last_block_defining_the_entry_point_wins() -> None:
    response = (
        "```python\ndef f(x):\n    return 1\n```\nBetter:\n```python\ndef f(x):\n    return 2\n```"
    )
    assert extract_chat(response, "f").program == "def f(x):\n    return 2\n"


def test_bare_code_with_surrounding_prose() -> None:
    response = "Sure! Here it is:\n\ndef f(x):\n    return x + 1\n\nThis adds one."
    r = extract_chat(response, "f")
    assert (r.failure, r.source, r.program) == (None, "bare", "def f(x):\n    return x + 1\n")


def test_unparseable_and_missing_outputs_are_extraction_failures() -> None:
    assert extract_chat("I cannot solve this problem.", "f").failure == "no_code"
    assert extract_chat("", "f").failure == "no_code"
    assert extract_chat("```python\n# just a comment\n```", "f").failure == "no_code"
    truncated = "```python\ndef f(x):\n    return (x +"
    assert extract_chat(truncated, "f").failure == "syntax_error"
    renamed = "```python\ndef g(x):\n    return x\n```"
    assert extract_chat(renamed, "f").failure == "missing_entry_point"
    renamed_and_cut = "```python\ndef g(x):\n    if"
    assert extract_chat(renamed_and_cut, "f").failure == "syntax_error"


def test_a_truncated_function_is_dropped_not_cut_inside_its_body() -> None:
    code = "def helper():\n    return 1\n\ndef f(x):\n    for i in range(x):\n        if i >"
    assert parseable_span(code) == "def helper():\n    return 1\n"
    assert extract_chat("```python\n" + code, "f").failure == "syntax_error"


def test_base_completion_continues_the_prompt() -> None:
    r = extract_completion(HE_PROMPT, BODY, EP, HE_PROMPT)
    assert (r.failure, r.source) == (None, "prompt+completion")
    assert r.program == HE_PROMPT.replace("\n\n\n", "\n") + BODY
    assert extract_completion(HE_PROMPT, "   \n", EP).failure == "no_code"
    cut = extract_completion(
        HE_PROMPT, "    for i in range(len(numbers)):\n        if numbers[i] >", EP
    )
    assert cut.failure == "syntax_error"


def test_mbpp_base_completion_after_a_docstring_prompt() -> None:
    prompt = '"""\nWrite a function to add.\nassert add(1, 2) == 3\n"""\n'
    r = extract_completion(prompt, "def add(a, b):\n    return a + b\n", "add", "import math")
    assert r.program == "def add(a, b):\n    return a + b\n"  # unused prompt import dropped


def test_a_local_variable_does_not_pull_in_a_same_named_test_call() -> None:
    response = "```python\ndef f(x):\n    out = x * 2\n    return out\n\nout = f(10 ** 9)\n```"
    assert extract_chat(response, "f").program == "def f(x):\n    out = x * 2\n    return out\n"


def test_globals_and_star_imports_are_kept() -> None:
    response = (
        "```python\nfrom math import *\nCOUNT = 0\n\ndef f(x):\n    global COUNT\n"
        "    COUNT = COUNT + 1\n    return floor(x)\n```"
    )
    program = extract_chat(response, "f").program
    assert program is not None
    assert program.startswith("from math import *\n") and "COUNT = 0\n" in program
