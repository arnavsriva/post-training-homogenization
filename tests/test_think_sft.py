"""Think-SFT in RQ1's main chain (D-069 to D-071): the reasoning_chat format, per-model budgets
and context, checks, the reasoning-inclusive metrics, the A100 rule, the budget projection and
the 5-stage RQ1 attribution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from homog.analysis.budget import JobCost, runs_on
from homog.analysis.rq1 import attribution, chain_stages
from homog.checks.compute import ChecksConfig, Thresholds, build_cells, judge
from homog.generate.config import ExperimentConfig, ModelRef, load_prompt_registry
from homog.generate.plan import (
    ModelSpec,
    TaskData,
    context_length,
    max_tokens_for,
    resolve_model,
    task_max_new_tokens,
)
from homog.generate.prompting import build_input
from homog.generate.usage import load_compute_rates
from homog.jobs.gpu import GpuInfo
from homog.jobs.plan import load_plan, plan_jobs
from homog.jobs.queue import JobQueue
from homog.jobs.runner import RunnerOptions, gpu_too_small, select_jobs
from homog.jobs.smoke import smoke_experiment
from homog.metrics.config import load_metrics_settings
from homog.metrics.prompt_metrics import Sample, prompt_metrics
from homog.models.registry import load_dataset_registry, load_model_registry
from homog.tasks.prompts import Prompt
from homog.verify.code_verifier import extract_program
from homog.verify.truncation import graded_record

REPO = Path(__file__).resolve().parents[1]
FORMATS = load_prompt_registry(REPO / "configs" / "prompts.yaml")
MODELS = load_model_registry(REPO / "configs" / "models.yaml")
SETTINGS = load_metrics_settings(REPO / "configs" / "metrics.yaml")
DOMAINS = {
    d.task: d.domain for d in load_dataset_registry(REPO / "configs" / "datasets.yaml").datasets
}
RATES = load_compute_rates(REPO / "configs" / "compute.yaml")
THINK = {"lineage": "olmo3_7b_instruct", "stage": "sft_think_warmstart"}
BUDGETS = {"humanevalplus": 2048, "mbppplus": 2048, "math500": 4096, "noveltybench": 2048}


def opens_think(messages: list[dict]) -> str:
    return (
        "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n<think>"
    )


# --- the format -------------------------------------------------------------------------------


def test_reasoning_chat_keeps_the_instruction_and_drops_prefix_and_stops() -> None:
    code = Prompt("HumanEval/0", "humanevalplus", "def f(x):\n    pass\n", split="test",
                  metadata={"entry_point": "f"})  # fmt: skip
    mi = build_input(code, FORMATS.get("humanevalplus"), "reasoning_chat", render_chat=opens_think)
    chat = FORMATS.get("humanevalplus").chat
    assert chat.user.split("{prompt}")[0] in mi.text  # the chat stages' instruction
    assert mi.assistant_text == "" and mi.stop == () and chat.assistant_prefix not in mi.text
    assert mi.reasoning_open and mi.reasoning_close == "</think>"
    math = Prompt("t/1", "math500", "What is 1+1?", split="test", metadata={"answer": "2"})
    mi = build_input(math, FORMATS.get("math500"), "reasoning_chat", render_chat=opens_think)
    assert "\\boxed{}" in mi.text and mi.text.endswith("<think>")
    with pytest.raises(ValueError, match="assistant_prefill"):
        build_input(math, FORMATS.get("math500"), "reasoning_chat", "\n</think>\n", opens_think)


def _rec(text: str, finish: str = "stop", task: str = "math500") -> dict:
    return {"text": text, "prompt_format": "reasoning_chat", "finish_reason": finish,
            "task": task, "decoding": {"stop": []}, "assistant_text": "",
            "reasoning_close": "</think>", "reasoning_open": True}  # fmt: skip


def test_reasoning_chat_is_graded_after_the_think_block() -> None:
    g = graded_record(_rec("try \\boxed{1}</think>So \\boxed{2}"))
    assert g["text"] == "So \\boxed{2}" and not g["truncated"] and not g["output_blank"]
    g = graded_record(_rec("long reasoning \\boxed{1}", finish="length"))
    assert g["text"] == "" and g["truncated"]  # cut inside the reasoning: no answer
    prompt = Prompt("HumanEval/9", "humanevalplus", "def f(x):\n    pass\n", split="test",
                    metadata={"entry_point": "f"})  # fmt: skip
    draft = "```python\ndef f(x):\n    return 0\n```\n"
    text = draft + "</think>\n```python\ndef f(x):\n    return 2 * x\n```"
    ex = extract_program(prompt, graded_record(_rec(text, task="humanevalplus")), lambda p: p.text)
    assert ex.program is not None and "2 * x" in ex.program and "return 0" not in ex.program


# --- per-model budgets and context ------------------------------------------------------------


def _config(**model: object) -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "name": "x", "backend": "transformers", "seed": 1, "k": 2, "decoders": ["native"],
        "max_new_tokens": None, "max_model_len": 4096,
        "models": [{**THINK, **model}],
        "tasks": [{"task": "math500"}, {"task": "humanevalplus", "max_new_tokens": 999}],
    })  # fmt: skip


def test_a_models_budget_and_context_beat_the_task_and_experiment() -> None:
    cfg = _config(max_new_tokens={"math500": 4096}, max_model_len=5120)
    spec = resolve_model(cfg.models[0], MODELS)
    assert spec.native_format == "reasoning_chat" and spec.display == "Think-SFT"
    math = TaskData("math500", "test", "math500-test", (), (), None)
    code = TaskData("humanevalplus", "test", "he", (), (), 999)
    assert task_max_new_tokens(cfg, math, spec) == 4096
    assert task_max_new_tokens(cfg, code, spec) == 999  # no own budget: the task's
    assert task_max_new_tokens(cfg, math) is None  # without the spec: the experiment's
    assert context_length(cfg, spec) == 5120 and context_length(cfg) == 4096
    assert max_tokens_for(827, cfg, 4096, 5120) == 4096  # the longest MATH-500 input fits
    assert max_tokens_for(827, cfg, 4096) == 4096 - 827  # at 4096 it would not
    with pytest.raises(ValueError, match="does not run"):
        _config(max_new_tokens={"noveltybench": 2048})


def test_main_runs_think_sft_on_both_decoders_with_the_shared_budgets_on_an_a100() -> None:
    from homog.generate.config import load_experiment

    main = load_experiment(REPO / "configs" / "experiments" / "main.yaml")
    ref = next(m for m in main.models if m.stage == "sft_think_warmstart")
    assert main.decoders_for(ref) == ("native", "deployed")  # the full grid (D-072)
    # the equal budgets of D-072 are the tasks' (D-070's own budgets became everyone's)
    assert not ref.max_new_tokens and ref.max_model_len is None and main.max_model_len == 6144
    assert {t.task: t.max_new_tokens for t in main.tasks} == BUDGETS
    assert ref.min_gpu_memory_gb and ref.min_gpu_memory_gb > 24
    assert MODELS.lineages["olmo3_7b_instruct"].stage("sft_think_warmstart").assistant_prefill == ""


def test_rerun_entries_drop_a_models_own_budget() -> None:
    from homog.analysis.truncation import _rerun_ref

    ref = ModelRef.model_validate({**THINK, "max_new_tokens": {"math500": 4096},
                                   "max_model_len": 5120})  # fmt: skip
    out = _rerun_ref(ref, ("reasoning_chat",), {"reasoning_chat"})
    assert out.max_new_tokens is None and out.max_model_len is None


# --- checks -----------------------------------------------------------------------------------


def _graded(texts: list[str], finish: list[str]) -> list[dict]:
    rows = []
    for i, (t, f) in enumerate(zip(texts, finish, strict=True)):
        r = {**_rec(t, f), "decoding": {"name": "native", "stop": []}, "model_id": "m",
             "revision": "r", "prompt_id": f"p{i}", "sample_idx": 0}  # fmt: skip
        rows.append(graded_record(r))
    return rows


def test_truncated_inside_the_reasoning_is_not_empty() -> None:
    g = _graded(
        ["thinking"] * 30 + ["x</think>"] * 5 + ["x</think>\\boxed{1}"] * 5,
        ["length"] * 30 + ["stop"] * 10,
    )
    (cell,) = build_cells(g, [], ChecksConfig())
    assert cell.empty == pytest.approx(5 / 40)  # finished with a blank answer
    assert cell.truncated == pytest.approx(30 / 40) and cell.no_answer == pytest.approx(30 / 40)
    findings = judge([cell], Thresholds())
    assert all(f.level != "stop" for f in findings)  # a long trace never stops the lineage
    chat = [{**r, "prompt_format": "chat"} for r in g]
    (plain,) = build_cells(chat, [], ChecksConfig())
    assert plain.no_answer is None


# --- metrics ----------------------------------------------------------------------------------


def test_full_output_view_and_entropy_read_the_reasoning() -> None:
    task = SETTINGS.tasks["math500"]
    samples = [
        Sample(i, f"\\boxed{{{i}}}", 10, False, status="pass", reference_ok=True,
               full_text=f"step {i} same words here</think>\\boxed{{{i}}}", entropy_mean=0.5 + i)
        for i in range(4)
    ]  # fmt: skip
    rec = prompt_metrics(samples, task, SETTINGS, lambda view, texts: np.eye(len(texts)))
    m = rec["metrics"]
    assert m["token_entropy"] == pytest.approx(2.0)
    assert m["full_distinct_1"] is not None and m["full_compression_ratio"] is not None
    assert rec["len_full"] > rec["len_all"] and rec["n_with_reasoning"] == 4
    plain = [Sample(i, f"\\boxed{{{i}}}", 10, False, "pass", reference_ok=True) for i in range(4)]
    rec2 = prompt_metrics(plain, task, SETTINGS, lambda view, texts: np.eye(len(texts)))
    assert rec2["metrics"]["token_entropy"] is None and rec2["n_with_reasoning"] == 0
    assert rec2["len_full"] == rec2["len_all"]  # no reasoning: the graded text


# --- the A100 rule and the projection ---------------------------------------------------------

L4 = GpuInfo("NVIDIA L4", 23034, 8.9)
A100 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, 8.0)


def test_think_sft_generation_waits_for_an_a100_and_the_rest_runs(tmp_path: Path) -> None:
    jobs = plan_jobs(REPO / "configs" / "queue.yaml", REPO, groups=["olmo_core_native"])
    gens = [j for j in jobs if j.kind == "generate"]
    assert [j.model.split("/")[1] for j in gens] == [
        "base",
        "sft_think_warmstart",
        "sft",
        "dpo",
        "rlvr",
    ]
    think = next(j for j in gens if "think" in j.model)
    assert think.min_gpu_memory_gb == 32 and gpu_too_small(think, L4) and not gpu_too_small(
        think, A100)  # fmt: skip
    q = JobQueue(tmp_path / "queue")
    q.seed(jobs)
    opts = RunnerOptions(resource="gpu", repo_root=REPO, output_root=tmp_path, host="me")
    on_l4 = select_jobs(q.load(), opts, q.dir, {}, L4)
    assert think.id not in {e.id for e in on_l4.runnable}
    assert any(e.id == think.id and why.startswith("gpu:") for e, why in on_l4.blocked)
    assert {j.id for j in gens} - {think.id} <= {e.id for e in on_l4.runnable}
    assert think.id in {e.id for e in select_jobs(q.load(), opts, q.dir, {}, A100).runnable}


def test_a100_only_jobs_are_priced_on_the_a100_in_the_l4_column() -> None:
    jobs = plan_jobs(REPO / "configs" / "queue.yaml", REPO, groups=["olmo_core_native"])
    think = next(j for j in jobs if j.kind == "generate" and "think" in j.model)
    gpus = {g.name: g for g in RATES.gpus if g.name}
    assert runs_on(gpus["L4"], think, RATES) is gpus["A100 40GB"]
    cost = JobCost(think, 1, {"L4": (1.0, 1.0), "A100 40GB": (2.0, 2.0)}, moved={"L4": "A100 40GB"})
    assert cost.units("L4", RATES) == cost.units("A100 40GB", RATES) == (10.8, 10.8)


def test_queue_order_puts_rq1_first_and_runs_think_sft_deployed_on_colab() -> None:
    plan = load_plan(REPO / "configs" / "queue.yaml")
    assert [g.name for g in plan.groups] == ["olmo_core_native", "tulu_core_native", "rlzero",
                                             "rl_trajectory", "decoding_sweep", "tulu_deployed",
                                             "olmo_deployed", "think"]  # fmt: skip
    deployed = plan_jobs(REPO / "configs" / "queue.yaml", REPO, groups=["olmo_deployed"])
    think = [j for j in deployed if "think" in j.model and j.kind == "generate"]
    assert len(think) == 1 and think[0].platform == "colab" and think[0].min_gpu_memory_gb


def test_smoke_copy_keeps_the_budgets_small_and_in_proportion() -> None:
    import yaml

    exp = yaml.safe_load((REPO / "configs" / "experiments" / "main.yaml").read_text())
    out = smoke_experiment(exp, 48)
    assert out["max_new_tokens"] == 48 and not any("max_new_tokens" in t for t in out["tasks"])
    exp["models"][1]["max_new_tokens"] = {"math500": 4096}  # a model's own (D-070) stays 2x
    ref = smoke_experiment(exp, 48)["models"][1]
    assert ref["max_new_tokens"] == {"math500": 96}


# --- RQ1 --------------------------------------------------------------------------------------


def test_chains_split_the_sft_step_at_the_warm_start() -> None:
    olmo = chain_stages(MODELS, "olmo3_7b_instruct")
    assert [s.display for s in olmo] == ["Base", "Think-SFT", "Instruct-SFT", "Instruct-DPO",
                                         "Instruct"]  # fmt: skip
    assert [s.column for s in olmo] == ["base", "warm start", "sft", "dpo", "rlvr"]
    assert olmo[1].prompt_format == "reasoning_chat" and olmo[0].prompt_format == "base_fewshot"
    tulu = chain_stages(MODELS, "tulu3_8b")
    assert [s.column for s in tulu] == ["base", "sft", "dpo", "rlvr"]
    with pytest.raises(ValueError, match="chain"):
        from homog.models.registry import LineageEntry

        LineageEntry.model_validate({"description": "x", "chain": ["nope"], "stages": [
            {"stage": "base", "kind": "base", "model_id": "a/b"}]})  # fmt: skip


def _metric_records(chain, values: list[float], tasks=("math500",), n: int = 30, drop=()):
    rng = np.random.default_rng(0)
    out = []
    for s, v in zip(chain, values, strict=True):
        if s.stage in drop:
            continue
        for task in tasks:
            for i in range(n):
                noise = float(rng.normal(0, 0.01))
                out.append({"model_id": s.model_id, "revision": s.revision,
                            "lineage": s.lineage, "stage": s.stage,
                            "prompt_format": s.prompt_format, "task": task,
                            "prompt_id": f"{task}-{i}", "decoding": "native",
                            "metrics": {"vendi": v + noise, "token_entropy": 1.0},
                            "len_all": 100.0 + i, "len_full": 300.0 + i})  # fmt: skip
    return out


def test_attribution_reports_five_stages_and_four_transitions() -> None:
    olmo = chain_stages(MODELS, "olmo3_7b_instruct")
    recs = _metric_records(olmo, [8.0, 6.0, 5.0, 4.5, 3.0])
    levels, trans = attribution(recs, [olmo], DOMAINS, SETTINGS, metrics=["vendi"])
    assert list(levels.display) == ["Base", "Think-SFT", "Instruct-SFT", "Instruct-DPO",
                                    "Instruct"]  # fmt: skip
    assert list(trans.transition) == ["Base -> Think-SFT", "Think-SFT -> Instruct-SFT",
                                      "Instruct-SFT -> Instruct-DPO",
                                      "Instruct-DPO -> Instruct"]  # fmt: skip
    assert trans.delta_raw.to_numpy() == pytest.approx([-2.0, -1.0, -0.5, -1.5], abs=0.02)
    assert trans.share_raw.sum() == pytest.approx(1.0)
    assert (trans.delta_raw_hi < 0).all()  # paired CIs exclude zero
    assert set(levels.domain) == {"math"} and (levels.prompts == 30).all()


def test_a_missing_stage_is_skipped_never_interpolated_and_domains_pool_tasks() -> None:
    olmo = chain_stages(MODELS, "olmo3_7b_instruct")
    recs = _metric_records(olmo, [8.0, 6.0, 5.0, 4.5, 3.0], tasks=("humanevalplus", "mbppplus"),
                           n=12, drop=("sft_think_warmstart",))  # fmt: skip
    levels, trans = attribution(recs, [olmo], DOMAINS, SETTINGS, metrics=["vendi"])
    assert "Think-SFT" not in set(levels.display) and (levels.prompts == 24).all()
    first = trans.iloc[0]
    assert first.transition == "Base -> Instruct-SFT" and first.skipped == "Think-SFT"
    assert first.delta_raw == pytest.approx(-3.0, abs=0.02)


def test_rq1_figure_renders(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from homog.analysis.rq1_figure import plot_attribution

    olmo, tulu = chain_stages(MODELS, "olmo3_7b_instruct"), chain_stages(MODELS, "tulu3_8b")
    recs = _metric_records(olmo, [8.0, 6.0, 5.0, 4.5, 3.0]) + _metric_records(
        tulu, [7.0, 5.5, 5.0, 4.0]
    )
    levels, trans = attribution(recs, [olmo, tulu], DOMAINS, SETTINGS, metrics=["vendi"])
    assert isinstance(levels, pd.DataFrame) and len(trans) == 7
    out = plot_attribution(levels, trans, "vendi", tmp_path / "rq1_vendi.png")
    assert out.exists() and out.stat().st_size > 10_000


def test_model_spec_defaults_have_no_overrides() -> None:
    spec = ModelSpec("l", "s", "sft", "m", "r", None, "chat", ("chat",), "", ())
    assert spec.budget_for("math500") is None and spec.max_model_len is None


def test_a_stage_is_found_under_another_lineage_label() -> None:
    think = chain_stages(MODELS, "olmo3_7b_think")
    olmo = chain_stages(MODELS, "olmo3_7b_instruct")
    recs = _metric_records(think, [5.0, 4.0, 3.0], drop=("sft",))
    recs += [
        r for r in _metric_records(olmo, [5.0, 0, 0, 0, 0]) if r["stage"] == "sft_think_warmstart"
    ]
    levels, trans = attribution(recs, [think], DOMAINS, SETTINGS, metrics=["vendi"])
    assert list(levels.display) == ["Think-SFT", "Think-DPO", "Think"] and not trans.skipped.any()
