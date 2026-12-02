"""The truncation policy (the author's Q-001 decision, D-045): grading cut-offs, the verdicts
and counts, status flags, the rerun queue, and pass@k with reruns substituted."""

from pathlib import Path

import pytest
import yaml

from fakes import Harness
from homog.analysis.status import main as status_main
from homog.analysis.truncation import (
    passk_comparison,
    plan_reruns,
    rerun_name,
    rerun_yaml,
    scan_run,
    with_reruns,
)
from homog.analysis.verdict_summary import load_verdicts, passk_table, verdict_counts
from homog.generate.config import ExperimentConfig, TaskRef, load_experiment
from homog.generate.plan import resolve_model
from homog.generate.runner import load_registries, run_experiment, select_tasks
from homog.generate.shards import read_jsonl
from homog.models.registry import load_dataset_registry
from homog.verify.code_verifier import CodeVerifier
from homog.verify.config import (
    CodeSettings,
    GradingSettings,
    MathSettings,
    PassAtKSettings,
    TruncationSettings,
)
from homog.verify.math_verifier import MathVerifier
from homog.verify.records import Judgement, status_of
from homog.verify.stage import VERDICTS_DIR, Verifier, VerifyOptions, verify_run
from homog.verify.truncation import apply_policy, graded_text
from verify_fixtures import (
    HE_SOLUTION,
    fake_loader,
    gen_record,
    graded,
    humaneval_prompt,
    math_prompt,
    write_generation_unit,
)

REPO = Path(__file__).resolve().parents[1]
REGS = load_registries(REPO / "configs")
DATASETS = load_dataset_registry(REPO / "configs" / "datasets.yaml")
HE_DEF = "def has_close_elements(numbers, threshold):\n"
STOP = "\nProblem:"


# --- grading ----------------------------------------------------------------------------------


def test_base_fewshot_text_is_cut_at_the_first_stop_and_is_then_not_truncated() -> None:
    runs_on = "x = 2, so \\boxed{2}.\n\nProblem:\nWhat is 3+3?\n\nSolution: \\boxed{6}"
    base = gen_record("math500", "p", runs_on, prompt_format="base_fewshot", stop=(STOP,),
                      finish_reason="length")  # fmt: skip
    g = graded_text(base)
    assert (g.text, g.stop_cut, g.truncated) == ("x = 2, so \\boxed{2}.\n", STOP, False)
    # A stop added for grading only (verify.yaml) cuts the same way.
    other = gen_record("math500", "p", "\\boxed{2}\nQuestion: next", prompt_format="base_fewshot",
                       finish_reason="length")  # fmt: skip
    assert graded_text(other).truncated
    g = graded_text(other, ["\nQuestion:"])
    assert (g.text, g.stop_cut, g.truncated) == ("\\boxed{2}", "\nQuestion:", False)
    # Chat outputs are not cut; a length stop without a stop sequence is truncation.
    chat = gen_record("math500", "p", runs_on, stop=(STOP,), finish_reason="length")
    assert graded_text(chat) == type(g)(runs_on, None, True)
    assert not graded_text(gen_record("math500", "p", "\\boxed{2}")).truncated


def test_truncated_samples_with_nothing_gradable_fail_and_are_not_extraction_failures() -> None:
    no_answer = Judgement(outcome="no_answer")
    j = apply_policy(no_answer, truncated=True)
    assert (j.outcome, j.error, status_of(j.outcome)) == (
        "truncated_no_answer",
        "no_answer",
        "fail",
    )
    j = apply_policy(Judgement(outcome="syntax_error", error="`f` does not parse"), True)
    assert j.error == "syntax_error: `f` does not parse"
    assert apply_policy(no_answer, truncated=False) == no_answer
    for outcome in ("pass", "wrong_answer", "timeout"):
        assert apply_policy(Judgement(outcome=outcome), True).outcome == outcome


def test_truncated_math_counts_only_a_complete_answer() -> None:
    p = math_prompt(answer="12")
    texts = [
        "Adding up, \\boxed{12}. Let me double-check by another",  # closed box: graded
        "Adding up, the answer is 12. Let me double-check by",  # sentence ended: graded
        "Adding up, the answer is 12",  # may be "125" cut off: not gradable
        "Adding up, the answer is $12",  # unclosed math: not gradable
        "Adding up, \\boxed 12",  # \boxed 5 form at the very end: not gradable
        "Adding up, \\boxed{1",  # unterminated box
    ]
    records = [
        gen_record("math500", p.id, t, i, finish_reason="length") for i, t in enumerate(texts)
    ]
    out = MathVerifier(MathSettings(), workers=0).verify(graded(records), {p.id: p})
    assert [j.outcome for j in out] == ["pass", "pass", *["no_answer"] * 4]
    # The same text, finished: "the answer is 12" at the end is a complete answer.
    done = [gen_record("math500", p.id, texts[2], 0)]
    assert MathVerifier(MathSettings(), workers=0).verify(graded(done), {p.id: p})[0].outcome == (
        "pass"
    )


def _make(kind: str) -> Verifier:
    if kind == "code":
        settings = CodeSettings(min_timeout_s=2.0, max_timeout_s=10.0, memory_mb=1024)
        return CodeVerifier(settings, lambda p: p.text, workers=2)
    return MathVerifier(MathSettings(), workers=0)


def test_stage_verdicts_counts_and_passk_keep_truncated_samples(tmp_path: Path) -> None:
    he, mp = humaneval_prompt(), math_prompt(answer="12")
    code = [
        gen_record("humanevalplus", he.id, HE_DEF + HE_SOLUTION, 0),
        gen_record(
            "humanevalplus",
            he.id,
            HE_DEF + HE_SOLUTION + "\n# now a test\nprint(",
            1,
            finish_reason="length",
        ),
        gen_record(
            "humanevalplus", he.id, HE_DEF + "    for i in range(len(", 2, finish_reason="length"
        ),
        gen_record("humanevalplus", he.id, "I cannot do this.", 3),
    ]
    model = "org__model@aaaaaaaaaaaa"
    write_generation_unit(tmp_path, "exp", model, "humanevalplus", "native", [code])
    base = dict(prompt_format="base_fewshot", stop=(STOP,), max_tokens=2400)
    math = [
        # Runs on into the next exemplar: cut at the stop sequence, so not truncated.
        gen_record(
            "math500", mp.id, " So \\boxed{12}.\nProblem:\nNext?", 0, finish_reason="length", **base
        ),
        gen_record("math500", mp.id, " The answer is 12", 1, finish_reason="length", **base),
        gen_record("math500", mp.id, " I give up.", 2, **base),
        gen_record("math500", mp.id, " \\boxed{13}", 3, **base),
    ]
    write_generation_unit(tmp_path, "exp", f"{model}~base_fewshot", "math500", "native", [math])
    verify_run(tmp_path, "exp", DATASETS, fake_loader([he, mp]), _make, VerifyOptions())

    vdir = tmp_path / VERDICTS_DIR / "exp"
    c = read_jsonl(vdir / model / "humanevalplus" / "native" / "shard_0000.jsonl")
    assert [(v["outcome"], v["status"], v["truncated"]) for v in c] == [
        ("pass", "pass", False),
        ("pass", "pass", True),  # finished its function, then ran into the budget
        ("truncated_no_answer", "fail", True),
        ("no_code", "extraction_failed", False),
    ]
    assert c[2]["error"].startswith("syntax_error") and c[1]["max_tokens"] == 384
    m = read_jsonl(vdir / f"{model}~base_fewshot" / "math500" / "native" / "shard_0000.jsonl")
    assert [(v["outcome"], v["truncated"], v["stop_cut"]) for v in m] == [
        ("pass", False, STOP),
        ("truncated_no_answer", True, None),
        ("no_answer", False, None),
        ("wrong_answer", False, None),
    ]
    assert m[0]["finish_reason"] == "length" and m[0]["max_tokens"] == 2400

    verdicts = load_verdicts(vdir)
    counts = verdict_counts(verdicts).set_index("task")
    assert counts.loc["humanevalplus-test", "truncation_rate"] == 0.5
    assert counts.loc["math500-test", "truncation_rate"] == 0.25
    assert counts.loc["math500-test", "stop_cut"] == 1
    row = counts.loc["math500-test"]
    assert (row["pass"], row["fail"], row["extraction_failed"]) == (1, 2, 1)
    assert (row["truncated_no_answer"], row["no_answer"]) == (1, 1)
    passk = passk_table(verdicts, PassAtKSettings(n_bootstrap=100), ks=[1]).set_index("task")
    assert passk.loc["humanevalplus-test", "pass_at_k"] == 0.5  # 2 of 4: n counts truncated
    assert passk.loc["math500-test", "pass_at_k"] == 0.25


def test_passk_refuses_cells_whose_prompts_have_different_n() -> None:
    v = {
        "model_id": "m",
        "revision": "r",
        "prompt_format": "chat",
        "task": "math500",
        "split": "test",
        "decoding": "native",
        "status": "pass",
        "reference_ok": None,
    }
    rows = [{**v, "prompt_id": "a"}] * 2 + [{**v, "prompt_id": "b"}]
    with pytest.raises(ValueError, match="n is fixed"):
        passk_table(rows, PassAtKSettings(n_bootstrap=10))


# --- status and the rerun queue ------------------------------------------------------------------


def _exp(**over: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "name": "exp",
        "backend": "transformers",
        "seed": 7,
        "k": 4,
        "max_new_tokens": 2400,
        "decoders": ["native", "deployed"],
        "models": [{"lineage": "cpu_smoke", "stage": "smoke", "base_format_control": True}],
        "tasks": [{"task": "math500"}, {"task": "humanevalplus"}],
    }
    return ExperimentConfig.model_validate({**base, **over})


def _unit(root: Path, fmt: str, task: str, decoder: str, truncated: dict[str, int],
          n_input: int, max_tokens: int = 2400) -> None:  # fmt: skip
    """A unit of the cpu_smoke model: prompts `<task>-0..4`, k = 4, the first
    `truncated[pid]` samples of each listed prompt truncated."""
    spec = resolve_model(_exp().models[0], REGS.models)
    records = [
        gen_record(
            task,
            f"{task}-{i}",
            "text",
            s,
            prompt_format=fmt,
            decoder=decoder,
            finish_reason="length" if s < truncated.get(f"{task}-{i}", 0) else "stop",
            max_tokens=max_tokens,
            n_input_tokens=n_input + i,
            model_id=spec.model_id,
        )
        for i in range(5)
        for s in range(4)
    ]
    write_generation_unit(root, "exp", spec.slug_for(fmt), task, decoder, [records])


def _status_run(root: Path) -> None:
    _unit(root, "chat", "math500", "native", {"math500-1": 2, "math500-3": 1}, 150)  # 15%: flag
    _unit(root, "chat", "math500", "deployed", {"math500-1": 1}, 150)  # 5%: not above
    _unit(root, "base_fewshot", "math500", "native", {}, 900)
    _unit(root, "base_fewshot", "math500", "deployed", {"math500-4": 4}, 900)  # 20%: flag
    _unit(root, "chat", "humanevalplus", "native", {"humanevalplus-2": 2}, 200)  # flag
    for fmt, n in (("chat", 200), ("base_fewshot", 600)):
        for dec in ("deployed", "native"):
            if (fmt, dec) != ("chat", "native"):
                _unit(root, fmt, "humanevalplus", dec, {}, n)


def test_scan_flags_cells_and_plans_one_rerun_per_model_and_budget(tmp_path: Path) -> None:
    _status_run(tmp_path)
    cells = scan_run(tmp_path, "exp", GradingSettings())
    rates = {(c.prompt_format, c.task, c.unit.decoding): c.rate for c in cells}
    assert rates[("chat", "math500", "native")] == 0.15
    assert rates[("chat", "math500", "deployed")] == 0.05
    flagged = sorted((c.prompt_format, c.task, c.unit.decoding) for c in cells if c.flagged(0.05))
    assert flagged == [
        ("base_fewshot", "math500", "deployed"),
        ("chat", "humanevalplus", "native"),
        ("chat", "math500", "native"),
    ]
    settings = TruncationSettings(rerun_max_new_tokens={"math500": 4096})
    (rerun,), notes = plan_reruns(_exp(), cells, REGS.models, settings)
    assert len(notes) == 1 and "no rerun budget for humanevalplus" in notes[0]
    c = rerun.config
    assert (c.name, c.max_new_tokens, c.k, c.seed) == ("exp_rerun", 4096, 4, 7)
    assert c.max_model_len == 904 + 4096  # longest base_fewshot math input + the budget
    assert c.decoders == ("native", "deployed")
    assert c.models[0].base_format_control  # both formats have a flagged cell
    (task,) = c.tasks
    assert (task.task, task.prompt_ids) == ("math500", ("math500-1", "math500-3", "math500-4"))
    assert rerun.n_prompts == 3 and rerun.file_name.endswith("__max4096.yaml")
    path = tmp_path / "q.yaml"
    path.write_text(rerun_yaml(rerun, "exp"))
    assert load_experiment(path) == c
    assert "15.0%" in path.read_text()


def test_rerun_plan_keeps_to_flagged_formats_and_larger_budgets(tmp_path: Path) -> None:
    _unit(tmp_path, "chat", "math500", "native", {"math500-0": 4}, 150)
    _unit(tmp_path, "base_fewshot", "math500", "native", {"math500-0": 4}, 900, max_tokens=4096)
    cells = scan_run(tmp_path, "exp", GradingSettings())
    exp = _exp(decoders=["native"], tasks=[{"task": "math500"}])
    (rerun,), notes = plan_reruns(exp, cells, REGS.models, TruncationSettings())
    ref = rerun.config.models[0]
    assert (ref.prompt_format, ref.base_format_control) == ("chat", False)
    assert "already had a budget >= 4096" in notes[0]
    assert rerun.config.max_model_len == 4096 + 154  # chat inputs only


def test_status_cli_prints_flags_and_queues_reruns_idempotently(tmp_path: Path, capsys) -> None:
    root = tmp_path / "out"
    _status_run(root)
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(yaml.safe_dump(_exp().model_dump(mode="json")))
    argv = ["--config", str(cfg), "--output-root", str(root), "--config-dir", str(REPO / "configs")]
    assert status_main([*argv, "--no-queue"]) == 0
    out = capsys.readouterr().out
    assert "3 of 8 cells flagged" in out and "would queue" in out and out.count("FLAG") == 3
    assert not (root / "reruns").exists()
    assert status_main(argv) == 0
    out = capsys.readouterr().out
    queued = list((root / "reruns" / "exp").glob("*.yaml"))
    assert len(queued) == 1 and "above D-012's 4096" in out
    first = queued[0].stat().st_mtime_ns
    assert status_main(argv) == 0 and queued[0].stat().st_mtime_ns == first
    assert "queued" in capsys.readouterr().out


def test_a_queued_rerun_generates_only_its_prompts(tmp_path: Path) -> None:
    _unit(tmp_path, "chat", "math500", "native", {"math500-2": 1, "math500-4": 3}, 60)
    cells = scan_run(tmp_path, "exp", GradingSettings())
    exp = _exp(decoders=["native"], tasks=[{"task": "math500"}], models=[
        {"lineage": "cpu_smoke", "stage": "smoke"}])  # fmt: skip
    (rerun,), _ = plan_reruns(exp, cells, REGS.models, TruncationSettings())
    (res,) = run_experiment(rerun.config, REGS, Harness().services(), tmp_path)
    assert res.n_new_shards == 1
    unit = tmp_path / rerun_name("exp") / cells[0].unit.model_dir / "math500" / "native"
    rows = read_jsonl(unit / "shard_0000.jsonl")
    assert sorted({r["prompt_id"] for r in rows}) == ["math500-2", "math500-4"] and len(rows) == 8
    assert {r["decoding"]["max_tokens"] for r in rows} == {4096}


def test_prompt_ids_select_exact_prompts_in_dataset_order() -> None:
    exp = _exp(tasks=[{"task": "math500", "prompt_ids": ["math500-3", "math500-1"]}])
    (td,) = select_tasks(exp, REGS, Harness().services()).values()
    assert [p.id for p in td.prompts] == ["math500-1", "math500-3"]
    shot = REGS.prompts.get("math500").base_fewshot.shot_ids[0]
    bad = _exp(tasks=[{"task": "math500", "prompt_ids": [shot, "nope"]}])
    with pytest.raises(ValueError, match="few-shot exemplar"):
        select_tasks(bad, REGS, Harness().services())
    with pytest.raises(ValueError, match="not both"):
        TaskRef(task="math500", n_prompts=2, prompt_ids=("a",))
    with pytest.raises(ValueError, match="unique"):
        TaskRef(task="math500", prompt_ids=("a", "a"))
    with pytest.raises(ValueError, match="reserved"):
        _exp(name="reruns")


# --- pass@k with the reruns ---------------------------------------------------------------


def _verdict(prompt: str, passed: bool, truncated: bool, decoding: str = "native") -> dict:
    return {
        "model_id": "org/model",
        "revision": "a" * 40,
        "prompt_format": "chat",
        "task": "math500",
        "split": "test",
        "decoding": decoding,
        "prompt_id": prompt,
        "status": "pass" if passed else "fail",
        "truncated": truncated,
        "reference_ok": None,
    }


def test_reruns_replace_the_truncated_prompts_of_flagged_cells_only() -> None:
    k = 4
    original = [
        _verdict(f"p{i}", passed=i >= 10, truncated=i < 10) for i in range(20) for _ in range(k)
    ]
    original += [_verdict("q", True, False, "deployed")] * k + [
        _verdict("r", False, True, "deployed")
    ] * k  # fmt: skip
    rerun = [
        _verdict(f"p{i}", passed=True, truncated=False) for i in range(1, 10) for _ in range(k)
    ]
    rerun += [_verdict("p0", True, False)] * (k - 1)  # incomplete: p0 keeps its samples
    rerun += [_verdict("r", True, False, "deployed")] * k  # r's cell is 50% truncated too
    rerun[0] = {**rerun[0], "truncated": True}
    merged, subs = with_reruns(original, rerun, flag_rate=0.05)
    assert len(merged) == len(original)
    by_cell = {s.cell[3]: s for s in subs}
    s = by_cell["native"]
    assert (s.truncated_prompts, s.replaced, s.still_truncated) == (10, 9, 1)
    assert by_cell["deployed"].replaced == 1
    table = passk_comparison(original, merged, PassAtKSettings(n_bootstrap=500), ks=[1])
    native = table[table["decoder"] == "native"].iloc[0]
    assert native["pass_at_k"] == 0.5 and native["pass_at_k_rerun"] == 0.95
    assert native["differs"]
    only = passk_comparison(original, merged, PassAtKSettings(n_bootstrap=50), [1], [s.cell])
    assert list(only["decoder"]) == ["native"]
