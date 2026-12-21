"""Sanity checks after each model (D-066) and the budget status (D-067)."""

import json
from pathlib import Path

import pytest
import yaml

from fakes import Harness
from homog.analysis.budget import measure, report, task_rate, tokens_per_sample, units_used
from homog.checks.compute import (
    CardReference,
    ChecksConfig,
    Thresholds,
    build_cells,
    cell_record,
    judge,
    load_checks_config,
    worst,
)
from homog.generate.usage import load_compute_rates
from homog.jobs.plan import plan_jobs
from homog.jobs.queue import DoneEntry, QueueState, TodoEntry
from homog.models.registry import load_model_registry

REPO = Path(__file__).resolve().parents[1]
MODEL, REV = "allenai/Olmo-3-7B-Instruct-SFT", "e1452fc572d51966ff4aaeb25118b891eb93e549"


def graded(n_prompts: int, k: int, task: str = "humanevalplus", text: str = "code") -> list[dict]:
    return [
        {"task": task, "decoding": {"name": "native"}, "prompt_format": "chat",
         "model_id": MODEL, "revision": REV, "prompt_id": f"p{i}", "sample_idx": j,
         "text": text, "truncated": False}
        for i in range(n_prompts) for j in range(k)
    ]  # fmt: skip


def verdicts(n_prompts: int, k: int, passes: int, status_else: str = "fail") -> list[dict]:
    return [
        {"task": "humanevalplus", "decoding": "native", "prompt_format": "chat",
         "prompt_id": f"p{i}", "status": "pass" if j < passes else status_else}
        for i in range(n_prompts) for j in range(k)
    ]  # fmt: skip


def checks(value: float, match: str = "exact", k: int = 1) -> ChecksConfig:
    ref = CardReference(model_id=MODEL, revision=REV, task="humanevalplus", k=k, value=value,
                        match=match, card_row="HumanEvalPlus", card_column="SFT")  # fmt: skip
    return ChecksConfig(thresholds=Thresholds(n_bootstrap=200), references=(ref,))


def levels(cfg: ChecksConfig, g: list[dict], v: list[dict]) -> dict[str, str]:
    return {f.what: f.level for f in judge(build_cells(g, v, cfg), cfg.thresholds)}


def test_pass_at_1_near_the_card_is_ok_and_far_below_stops() -> None:
    assert levels(checks(0.70), graded(40, 10), verdicts(40, 10, 7)) == {"pass@1 vs card": "ok"}
    assert levels(checks(0.80), graded(40, 10), verdicts(40, 10, 7))["pass@1 vs card"] == "warn"
    got = levels(checks(0.70), graded(40, 10), verdicts(40, 10, 1))
    assert got["pass@1 vs card"] == "stop"
    # the same gap on too few prompts (a --limit run) only warns
    assert levels(checks(0.70), graded(5, 10), verdicts(5, 10, 1))["pass@1 vs card"] == "warn"
    # a loose reference tolerates more: 0.70 vs 0.88 stops when exact, warns when loose
    assert levels(checks(0.88), graded(40, 10), verdicts(40, 10, 7))["pass@1 vs card"] == "stop"
    assert levels(checks(0.88, "loose"), graded(40, 10), verdicts(40, 10, 7)) == {
        "pass@1 vs card": "warn"
    }


def test_pass_at_10_is_compared_when_the_card_reports_it() -> None:
    cells = build_cells(graded(30, 16), verdicts(30, 16, 2), checks(0.8, k=10))
    assert set(cells[0].passk) == {1, 10} and cells[0].passk[10][0] > 0.8
    rec = json.loads(json.dumps(cell_record(cells[0])))  # the report file is plain JSON
    assert rec["references"][0]["value"] == 0.8 and rec["passk"]["10"][0] > 0.8


def test_empty_and_extraction_rates_can_stop_a_lineage() -> None:
    cfg = ChecksConfig(thresholds=Thresholds(n_bootstrap=200))
    got = levels(cfg, graded(30, 4, text="  "), verdicts(30, 4, 0, "extraction_failed"))
    assert got == {"empty": "stop", "extraction failed": "stop"}
    cells = build_cells(graded(30, 4, task="noveltybench"), [], cfg)
    assert cells[0].extraction_failed is None and worst(judge(cells, cfg.thresholds)) == "ok"


def test_repo_card_references_name_registry_checkpoints() -> None:
    cfg = load_checks_config(REPO / "configs" / "checks.yaml")
    reg = load_model_registry(REPO / "configs" / "models.yaml")
    pinned = {(s.model_id, s.revision) for lin in reg.lineages.values() for s in lin.stages}
    assert cfg.references and all((r.model_id, r.revision) in pinned for r in cfg.references)
    assert {r.k for r in cfg.references} == {1, 10}


# --- budget (D-067) -----------------------------------------------------------------------------

RATES = load_compute_rates(REPO / "configs" / "compute.yaml")


def test_units_used_counts_loads_and_generated_shards_only() -> None:
    usage = [
        {"event": "model_load", "est_units": 0.2, "gpu_name": "A100"},
        {"event": "shard", "est_units": 1.0, "gpu_name": "A100"},
        {"event": "shard", "est_units": 9.0, "gpu_name": "A100", "reused_from": "core"},
        {"event": "model", "est_units": 1.5, "gpu_name": "A100"},  # covers the two above
        {"event": "verify", "est_units": None, "gpu_name": None},
    ]
    assert units_used(usage) == {"A100": pytest.approx(1.2)}


def test_projection_prefers_measurements_then_the_prior() -> None:
    a100 = next(g for g in RATES.gpus if g.name == "A100 40GB")
    l4 = next(g for g in RATES.gpus if g.name == "L4")
    empty = measure([], RATES, set())
    assert task_rate(empty, RATES, a100, "math500") == (1893, 1893)  # the pilot prior
    lo, hi = task_rate(empty, RATES, l4, "math500")
    assert lo < hi < 1893  # scaled by the spec-sheet ratios
    assert tokens_per_sample(empty, RATES, "m@x", "math500", "native")[:2] == (380, 1269)
    usage = [{"event": "shard", "run": "core", "model": "m@x", "task": "math500",
              "decoder": "native", "n_samples": 10, "output_tokens": 5000, "wall_s": 2.0,
              "gpu_name": "NVIDIA A100-SXM4-40GB"}]  # fmt: skip
    m = measure(usage, RATES, {"core"})
    assert task_rate(m, RATES, a100, "math500") == (2500, 2500)
    assert tokens_per_sample(m, RATES, "m@x", "math500", "native") == (500, 500, "measured")
    assert tokens_per_sample(m, RATES, "m@x", "math500", "t06")[2].startswith("same checkpoint")
    assert measure(usage, RATES, {"other"}).lengths == {}  # lengths only from the plan's runs


def test_budget_report_warns_when_the_projection_exceeds_the_budget(tmp_path: Path) -> None:
    plan = tmp_path / "configs" / "queue.yaml"
    plan.parent.mkdir()
    plan.write_text(yaml.safe_dump({"groups": [
        {"name": "first", "experiment": str(REPO / "configs/experiments/pilot.yaml"),
         "models": ["olmo3_7b_instruct/sft"]},
        {"name": "second", "experiment": str(REPO / "configs/experiments/pilot.yaml"),
         "models": ["olmo3_7b_instruct/rlvr"]},
    ]}))  # fmt: skip
    jobs = plan_jobs(plan, REPO)
    services = Harness().services
    args = (plan, jobs, QueueState(), [], [], tmp_path, REPO, RATES)
    roomy = report(*args, budget=100.0, make_services=services)
    assert not roomy.over_budget and not any("WARNING" in line for line in roomy.lines)
    tight = report(*args, budget=0.01, make_services=services)
    text = "\n".join(tight.lines)
    assert tight.over_budget and "!!! WARNING" in text and "runs out in group first" in text
    # a finished job costs nothing more
    done = DoneEntry(**jobs[0].model_dump(), finished="t", host="h", wall_s=1.0, attempts=1)
    state = QueueState(done=[done])
    rep = report(plan, jobs, state, [], [], tmp_path, REPO, RATES, budget=0.01,
                 used_override=0.0, make_services=services)  # fmt: skip
    first = next(line for line in rep.lines if line.startswith("first"))
    assert "1/1  done" in first and " 0.0-0.0 " in first
    # a queued job's --limit (the smoke queue) bounds its samples
    todo = TodoEntry(**jobs[1].model_copy(update={"limit": 2}).model_dump())
    rep = report(plan, jobs, QueueState(todo=[todo]), [], [], tmp_path, REPO, RATES, budget=1.0,
                 make_services=services)  # fmt: skip
    second = next(line for line in rep.lines if line.startswith("second"))
    n_tasks = 4
    assert f" {2 * n_tasks * 16:,} " in second
