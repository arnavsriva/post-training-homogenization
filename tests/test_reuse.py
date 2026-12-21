"""Copying another run's samples (D-063), per-model tasks and raw_chat inputs (D-064)."""

from pathlib import Path

import numpy as np
import pytest

from fakes import Harness
from homog.analysis.projection import measure
from homog.generate.config import ExperimentConfig, load_prompt_registry
from homog.generate.prompting import build_input, ends_inside
from homog.generate.runner import RunOptions, load_registries, run_experiment
from homog.generate.shards import read_jsonl, read_npz, token_arrays
from homog.generate.usage import USAGE_FILE, load_compute_rates, read_usage
from homog.tasks.prompts import Prompt
from homog.verify.code_verifier import extract_program
from homog.verify.math_answer import extract_answer
from homog.verify.truncation import answer_region, graded_record

REPO = Path(__file__).resolve().parents[1]
REGS = load_registries(REPO / "configs")


def config(**over: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "name": "src",
        "backend": "transformers",
        "seed": 7,
        "k": 3,
        "max_new_tokens": 16,
        "shard_size": 3,
        "decoders": ["native", "deployed"],
        "models": [{"lineage": "cpu_smoke", "stage": "smoke"}],
        "tasks": [{"task": "math500"}, {"task": "noveltybench", "n_prompts": 4}],
    }
    return ExperimentConfig.model_validate({**base, **over})


def records(root: Path, run: str, decoder: str) -> list[dict]:
    return [
        {**r, "_file": str(f)}
        for f in sorted((root / run).rglob(f"{decoder}/shard_*.jsonl"))
        for r in read_jsonl(f)
    ]


def target(**over: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "name": "tgt",
        "shard_size": 2,
        "tasks": [{"task": "math500", "n_prompts": 3}, {"task": "noveltybench", "n_prompts": 4}],
        "reuse": [{"experiment": "src.yaml", "decoders": ["native"]}],
    }
    return config(**{**base, **over})


REUSE = RunOptions(reuse_runs=(("native", "src"),))


def test_matching_shards_are_copied_and_the_rest_generated(tmp_path: Path) -> None:
    h = Harness()
    run_experiment(config(), REGS, h.services(), tmp_path)
    loads = len(h.backends)
    run_experiment(target(), REGS, h.services(), tmp_path, opts=REUSE)
    assert len(h.backends) == loads + 1  # one load, for the deployed decoder only
    src = {
        (r["task"], r["prompt_id"], r["sample_idx"]): r for r in records(tmp_path, "src", "native")
    }
    copied = records(tmp_path, "tgt", "native")
    assert len(copied) == (3 + 4) * 3
    for r in copied:
        s = src[(r["task"], r["prompt_id"], r["sample_idx"])]
        assert r["text"] == s["text"] and r["seed"] == s["seed"] and r["experiment"] == "tgt"
        assert r["reused_from"]["experiment"] == "src"
        assert r["run_fingerprint"] != s["run_fingerprint"]
        # the per-token arrays moved with the record, to its new row
        mine = token_arrays(read_npz(Path(r["_file"]).with_suffix(".npz")), r["token_stats_row"])
        theirs = token_arrays(read_npz(Path(s["_file"]).with_suffix(".npz")), s["token_stats_row"])
        for k in mine:
            np.testing.assert_array_equal(mine[k], theirs[k])
    assert all(r["reused_from"] is None for r in records(tmp_path, "tgt", "deployed"))
    usage = read_usage(tmp_path / USAGE_FILE)
    reused = [u for u in usage if u["event"] == "shard" and u.get("reused_from")]
    assert len(reused) == 2 + 2 and all(u["run"] == "tgt" for u in reused)
    rates = load_compute_rates(REPO / "configs" / "compute.yaml")
    assert (
        measure(usage, "tgt", rates).rates
        == measure([u for u in usage if not u.get("reused_from")], "tgt", rates).rates
    )  # copies never count as throughput
    # rerunning is a no-op
    run_experiment(target(), REGS, h.services(), tmp_path, opts=REUSE)
    assert len(h.backends) == loads + 1


def test_a_source_with_other_settings_is_not_reused(tmp_path: Path) -> None:
    h = Harness()
    run_experiment(config(seed=8), REGS, h.services(), tmp_path)
    run_experiment(target(), REGS, h.services(), tmp_path, opts=REUSE)
    assert all(r["reused_from"] is None for r in records(tmp_path, "tgt", "native"))
    with pytest.raises(RuntimeError, match="reuse-only"):
        run_experiment(target(name="tgt2"), REGS, h.services(), tmp_path,
                       opts=RunOptions(reuse_runs=(("native", "src"),), reuse_only=True,
                                       decoders=("native",)))  # fmt: skip


def test_reuse_only_copies_without_loading_a_model(tmp_path: Path) -> None:
    h = Harness()
    run_experiment(config(), REGS, h.services(), tmp_path)
    loads = len(h.backends)
    opts = RunOptions(reuse_runs=(("native", "src"),), reuse_only=True, decoders=("native",))
    run_experiment(target(), REGS, h.services(), tmp_path, opts=opts)
    assert len(h.backends) == loads and len(records(tmp_path, "tgt", "native")) == 21


def test_reuse_config_is_checked() -> None:
    with pytest.raises(ValueError, match="reuse"):
        config(reuse=[{"experiment": "x.yaml", "decoders": ["t06"]}])
    with pytest.raises(ValueError, match="tasks"):
        config(models=[{"lineage": "cpu_smoke", "stage": "smoke", "tasks": ["mbppplus"]}])


def test_a_model_runs_only_its_own_tasks(tmp_path: Path) -> None:
    cfg = config(models=[{"lineage": "cpu_smoke", "stage": "smoke", "tasks": ["noveltybench"]}])
    run_experiment(cfg, REGS, Harness().services(), tmp_path)
    tasks = {r["task"] for r in records(tmp_path, "src", "native")}
    assert tasks == {"noveltybench"} and not list(tmp_path.rglob("math500"))


# --- raw_chat (D-064) ---------------------------------------------------------------------------

FORMATS = load_prompt_registry(REPO / "configs" / "prompts.yaml")


def test_raw_chat_sends_the_raw_text_and_notes_an_open_think_block() -> None:
    p = Prompt("t/1", "math500", "What is 1+1?", split="test", metadata={"answer": "2"})
    seen: list = []

    def opens_think(messages):
        seen.append(messages)
        return "<|user|>" + messages[0]["content"] + "<|assistant|>\n<think>"

    mi = build_input(p, FORMATS.get("math500"), "raw_chat", render_chat=opens_think)
    assert seen[0][0]["content"] == "What is 1+1?"  # no instruction appended
    assert mi.assistant_text == "" and mi.stop == () and mi.reasoning_open
    assert mi.reasoning_close == "</think>"
    plain = build_input(p, FORMATS.get("math500"), "raw_chat", render_chat=lambda m: "x: ")
    assert not plain.reasoning_open
    assert ends_inside("<think>a</think><think>", "<think>", "</think>")
    assert not ends_inside("<think>a</think>", "<think>", "</think>")


def _rec(text: str, opened: bool, finish: str = "stop", task: str = "math500") -> dict:
    return {
        "text": text, "prompt_format": "raw_chat", "finish_reason": finish, "task": task,
        "decoding": {"stop": []}, "assistant_text": "", "reasoning_close": "</think>",
        "reasoning_open": opened,
    }  # fmt: skip


def test_raw_chat_grades_the_answer_after_the_reasoning() -> None:
    assert (
        answer_region("think \\boxed{1}</think>So \\boxed{2}", "</think>", True) == "So \\boxed{2}"
    )
    assert answer_region("still thinking \\boxed{1}", "</think>", True) == ""
    assert answer_region("Answer: 3", "</think>", False) == "Answer: 3"
    g = graded_record(_rec("draft \\boxed{1}", opened=True, finish="length"))
    assert g["text"] == "" and g["truncated"]  # cut inside the reasoning: no answer
    g = graded_record(_rec("x</think>\\boxed{7}", opened=True))
    assert extract_answer(g["text"]).answer == "7"


def test_answer_lines_only_for_raw_chat() -> None:
    text = "Step 1 ...\nAnswer: $\\frac{1}{2}$"
    assert extract_answer(text).answer is None  # chat and base formats: unchanged
    got = extract_answer(text, answer_lines=True)
    assert (got.answer, got.method) == ("\\frac{1}{2}", "answer_line")
    assert extract_answer("Answer: 12", truncated=True, answer_lines=True).answer is None
    assert extract_answer("Answer: 12\n", truncated=True, answer_lines=True).answer == "12"
    assert extract_answer("\\boxed{3}\nAnswer: 4", answer_lines=True).answer == "3"


def test_raw_chat_code_is_extracted_after_the_reasoning() -> None:
    prompt = Prompt("HumanEval/9", "humanevalplus", "def f(x):\n    \"\"\"Double.\"\"\"\n",
                    split="test", metadata={"entry_point": "f"})  # fmt: skip
    draft = "```python\ndef f(x):\n    return 0\n```\n"
    text = draft + "</think>\n```python\ndef f(x):\n    return 2 * x\n```"
    rec = graded_record(_rec(text, opened=True, task="humanevalplus"))
    ex = extract_program(prompt, rec, lambda p: p.text)
    assert ex.program is not None and "2 * x" in ex.program and "return 0" not in ex.program


def test_a_source_must_hold_every_target_prompt(tmp_path: Path) -> None:
    from homog.generate.config import reuse_sources

    def write(name: str, tasks: str, reuse: str = "") -> Path:
        p = tmp_path / f"{name}.yaml"
        head = f"name: {name}\nbackend: transformers\nseed: 1\nk: 2\ndecoders: [native]\n"
        p.write_text(f"{head}models:\n  - {{lineage: cpu_smoke, stage: smoke}}\n"
                     f"tasks:\n{tasks}{reuse}")  # fmt: skip
        return p

    reuse = "reuse:\n  - {experiment: src.yaml, decoders: [native]}\n"
    sub = "  - {task: math500, n_prompts: 10}\n"
    write("src", "  - {task: math500}\n")
    ok = write("tgt", sub, reuse)
    assert set(reuse_sources(load(ok), ok)) == {"native"}
    for src_tasks, why in [
        ("  - {task: math500, n_prompts: 20}\n", "subset"),
        ("  - {task: math500, max_new_tokens: 64}\n", "max_new_tokens"),
        ("  - {task: mbppplus}\n", "no task math500"),
    ]:
        write("src", src_tasks)
        with pytest.raises(ValueError, match=why):
            reuse_sources(load(ok), ok)
    write("src", sub)  # the same selection is fine
    assert reuse_sources(load(ok), ok)


def load(p: Path) -> ExperimentConfig:
    from homog.generate.config import load_experiment

    return load_experiment(p)
