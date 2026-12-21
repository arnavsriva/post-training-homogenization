"""Pilot report and compute projection (D-057) on synthetic records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from homog.analysis.pilot_report import (
    bootstrap_means,
    comparisons,
    render_pilot,
    sample_frame,
    units_for,
)
from homog.analysis.projection import Measured, length_range, measure, project, rate_range
from homog.generate.config import ExperimentConfig
from homog.generate.plan import TaskData
from homog.generate.usage import load_compute_rates
from homog.metrics.config import load_metrics_settings
from homog.models.registry import load_model_registry
from homog.tasks.prompts import Prompt

REPO = Path(__file__).resolve().parents[1]
RATES = load_compute_rates(REPO / "configs" / "compute.yaml")
_FULL = load_metrics_settings(REPO / "configs" / "metrics.yaml")
SETTINGS = _FULL.model_copy(
    update={"aggregate": _FULL.aggregate.model_copy(update={"n_bootstrap": 2000})}
)
SFT = ("allenai/Olmo-3-7B-Instruct-SFT", "e1452fc572d51966ff4aaeb25118b891eb93e549", "sft")
RLVR = ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc", "rlvr")
DOMAINS = {"math500": "math", "noveltybench": "open_ended"}
N_PROMPTS, K = 30, 4


def _record(model, task, split, pid, i, n_tokens, entropy, cap=1024):
    mid, rev, stage = model
    return {
        "model_id": mid, "revision": rev, "resolved_sha": rev, "lineage": "olmo3_7b_instruct",
        "stage": stage, "stage_kind": stage, "prompt_format": "chat", "task": task,
        "split": split, "prompt_id": pid, "sample_idx": i, "text": "x",
        "decoding": {"name": "native", "max_tokens": cap, "stop": []},
        "n_tokens": n_tokens, "n_input_tokens": 100,
        "finish_reason": "length" if n_tokens >= cap else "stop",
        "entropy": {"mean": entropy},
        "timing": {"shard_wall_s": 100.0, "shard_samples": N_PROMPTS * K,
                   "shard_output_tokens": 50_000, "model_load_s": 60.0},
        "_shard": f"{stage}/{task}/shard_0000.jsonl",
    }  # fmt: skip


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    records, verdicts, metrics = [], [], []
    for model, n_pass, vendi, ent in ((SFT, 1, 3.0, 0.8), (RLVR, 3, 1.5, 0.3)):
        for task, split in (("math500", "test"), ("noveltybench", "curated")):
            for p in range(N_PROMPTS):
                pid = f"{task}/{p}"
                for i in range(K):
                    n = 1024 if (model is SFT and i == 0) else int(rng.integers(200, 600))
                    records.append(
                        _record(model, task, split, pid, i, n, ent + rng.normal(0, 0.05))
                    )
                    if task == "math500":
                        verdicts.append({"model_id": model[0], "revision": model[1],
                                         "prompt_format": "chat", "task": task, "split": split,
                                         "decoding": "native", "prompt_id": pid,
                                         "status": "pass" if i < n_pass else "fail",
                                         "reference_ok": True})  # fmt: skip
                m = {"vendi": vendi + rng.normal(0, 0.2)}
                if task == "math500":
                    m["cluster_distinct"] = float(rng.integers(1, 3)) if model is RLVR else None
                else:
                    m["distinct_classes"] = 4.0 if model is SFT else 2.0
                metrics.append({"model_id": model[0], "revision": model[1], "task": task,
                                "split": split, "decoding": "native", "prompt_format": "chat",
                                "prompt_id": pid, "metrics": m,
                                "len_all": float(rng.uniform(900, 1100)),
                                "len_correct": 800.0})  # fmt: skip
    return sample_frame(records), verdicts, metrics


def _order(samples):
    return [f"{SFT[0]}@{SFT[1][:12]}", f"{RLVR[0]}@{RLVR[1][:12]}"]


def test_paired_bootstrap_matches_the_mean():
    panel = np.array([[1.0, 2.0], [3.0, 5.0], [2.0, 2.0]])
    b = bootstrap_means(panel, SETTINGS.aggregate)
    assert np.allclose(b.mean, [2.0, 3.0])
    assert (b.lo <= b.mean).all() and (b.mean <= b.hi).all()


def test_comparisons_find_the_planted_differences(data):
    samples, verdicts, metrics = data
    comps = {(c.task, c.metric): c for c in comparisons(
        samples, verdicts, metrics, _order(samples), DOMAINS, SETTINGS, "native")}  # fmt: skip
    p1 = comps[("math500", "pass@1")]
    assert p1.prompts == N_PROMPTS
    assert p1.diffs[0][0] == pytest.approx(0.75 - 0.25)  # 3/4 vs 1/4 pass on every prompt
    p16 = comps[("math500", "pass@16")]  # k = 16 > n = 4 samples: listed, but n/a
    assert p16.prompts == 0 and p16.values == ["n/a", "n/a"]
    vendi = comps[("math500", "vendi")]
    d, _, hi = vendi.diffs[0]
    assert d == pytest.approx(-1.5, abs=0.2) and hi < 0  # RLVR less diverse, CI excludes 0
    assert ("math500", "vendi (lc)") in comps
    assert comps[("math500", "cluster_distinct")].prompts == 0  # SFT has < 2 correct everywhere
    nb = comps[("noveltybench", "distinct_classes")]
    assert nb.diffs[0][:1] == (-2.0,)
    ent = comps[("math500", "token entropy")]
    assert ent.diffs[0][0] == pytest.approx(-0.5, abs=0.05) and ent.diffs[0][2] < 0


def test_render_pilot_reports_cost_and_values(data):
    samples, verdicts, metrics = data
    usage = [
        {"event": "shard", "run": "pilot", "model_id": SFT[0], "resolved_sha": SFT[1],
         "prompt_format": "chat", "task": "math500", "split": "test", "decoder": "native",
         "wall_s": 3600.0, "output_tokens": 1_000_000, "gpu_name": "NVIDIA L4",
         "est_units": None},
        {"event": "model", "run": "pilot", "wall_s": 7200.0, "generate_s": 6600.0,
         "gpu_name": "NVIDIA L4", "est_units": 2 * 1.71, "status": "ok", "n_new_shards": 2},
        {"event": "verify", "run": "pilot", "wall_s": 360.0, "gpu_name": None,
         "est_units": None, "verdicts": 1000},
    ]  # fmt: skip
    text = render_pilot("pilot", samples, verdicts, metrics, usage, _order(samples), ["native"],
                        DOMAINS, SETTINGS, RATES)  # fmt: skip
    assert "olmo3_7b_instruct/sft (baseline)" in text
    assert "pass@1" in text and "vendi" in text and "token entropy" in text
    assert "olmo3_7b_instruct/rlvr - olmo3_7b_instruct/sft" in text
    assert "total logged units: 3.42" in text  # the model event; verify ran on CPU: unpriced
    assert units_for(usage[:1], RATES) == pytest.approx(1.71)  # priced from its GPU


def test_render_compares_only_the_models_that_ran_a_decoder(data):
    samples, _, _ = data
    rlvr = samples[samples.model == _order(samples)[1]].assign(decoder="deployed")
    both = pd.concat([samples, rlvr], ignore_index=True)
    text = render_pilot("core", both, [], [], [], _order(samples), ["native", "deployed"],
                        DOMAINS, SETTINGS, RATES)  # fmt: skip
    assert text.startswith("== Run: core ==")
    native, deployed = text.split("-- deployed:")
    assert "difference from olmo3_7b_instruct/sft" in native
    assert "difference from olmo3_7b_instruct/rlvr" in deployed  # SFT did not run deployed
    assert "token entropy" in deployed and "- olmo3_7b_instruct/sft" not in deployed
    assert "need the run's verify and metrics jobs" in text  # no verdicts or metrics yet


def test_length_range_opens_samples_cut_at_the_cap():
    s = pd.DataFrame({"n_tokens": [100, 1024], "n_input_tokens": [96, 96],
                      "hit_cap": [False, True]})  # fmt: skip
    assert length_range(s, 4096, None) == (562.0, (100 + 4000) / 2)
    assert length_range(s, 4096, 512) == ((100 + 512) / 2, (100 + 512) / 2)


def test_measure_and_rates():
    usage = [
        {"event": "shard", "run": "pilot", "task": "math500", "wall_s": 100.0,
         "output_tokens": 100_000, "gpu_name": "NVIDIA L4"},
        {"event": "shard", "run": "other", "task": "math500", "wall_s": 1.0,
         "output_tokens": 1, "gpu_name": "NVIDIA L4"},
        {"event": "model", "run": "pilot", "wall_s": 1000.0, "generate_s": 700.0,
         "status": "ok", "n_new_shards": 1},
    ]  # fmt: skip
    m = measure(usage, "pilot", RATES)
    assert m.rates == {("L4", "math500"): 1000.0} and m.overhead_s == 300.0
    l4, a100 = RATES.gpus[0], RATES.gpus[1]
    assert rate_range(m, RATES, l4, "math500") == (1000.0, 1000.0, "measured")
    lo, hi, how = rate_range(m, RATES, a100, "math500")
    assert lo == pytest.approx(1000 * 312 / 121) and hi == pytest.approx(1000 * 1555 / 300)
    assert how.startswith("L4 x 2.58-5.18")
    assert rate_range(m, RATES, l4, "mbppplus") is None


def test_projection_arithmetic(data):
    samples, _, _ = data
    models = load_model_registry(REPO / "configs" / "models.yaml")
    config = ExperimentConfig.model_validate({
        "name": "target", "backend": "vllm", "seed": 1, "k": 16, "max_model_len": 4096,
        "decoders": ["native", "deployed"],
        "models": [{"lineage": "olmo3_7b_instruct", "stage": "rlvr"},
                   {"lineage": "tulu3_8b", "stage": "sft"}],
        "tasks": [{"task": "math500"}],
    })  # fmt: skip
    prompts = tuple(Prompt(f"p{i}", "math500", "q", {}, split="test") for i in range(100))
    tasks = {("math500", "test"): TaskData("math500", "test", "math500", prompts, ())}
    measured = Measured({("L4", "math500"): 1000.0}, 600.0, None, None, "not measured")
    proj = project(config, models, tasks, DOMAINS, samples, measured, RATES)
    cells = proj.cells
    assert len(cells) == 4 and set(cells.samples) == {1600}
    rl = cells[(cells.model == "olmo3_7b_instruct/rlvr") & (cells.decoder == "native")].iloc[0]
    own = samples[(samples.model_id == RLVR[0]) & (samples.task == "math500")]
    assert rl.length_basis == "same checkpoint"
    assert rl.tokens_lo == pytest.approx(1600 * own.n_tokens.mean())  # nothing hit RLVR's cap
    assert rl["L4 h_lo"] == pytest.approx(rl.tokens_lo / 1000 / 3600)
    tulu = cells[cells.model == "tulu3_8b/sft"].iloc[0]
    assert tulu.length_basis == "range over 2 pilot checkpoints"
    assert tulu.tokens_hi > tulu.tokens_lo  # SFT's capped samples open up to 3996 tokens
    l4 = proj.totals.set_index("gpu").loc["L4"]
    assert l4.hours_lo == pytest.approx(cells["L4 h_lo"].sum() + 2 * 600 / 3600)
    assert l4.units_hi == pytest.approx(l4.hours_hi * 1.71)
    a100 = proj.totals.set_index("gpu").loc["A100 40GB"]
    assert a100.hours_lo < l4.hours_lo and a100.units_lo == pytest.approx(a100.hours_lo * 5.4)
    assert proj.cpu["verify_samples"] == 6400 and proj.cpu["verify_hours"] is None


def test_projection_uses_each_models_own_decoders(data):
    samples, _, _ = data
    models = load_model_registry(REPO / "configs" / "models.yaml")
    config = ExperimentConfig.model_validate({
        "name": "target", "backend": "vllm", "seed": 1, "k": 16, "max_model_len": 4096,
        "decoders": ["native", "deployed"],
        "models": [{"lineage": "olmo3_7b_instruct", "stage": "rlvr"},
                   {"lineage": "tulu3_8b", "stage": "sft", "decoders": ["deployed"]}],
        "tasks": [{"task": "math500"}],
    })  # fmt: skip
    prompts = tuple(Prompt(f"p{i}", "math500", "q", {}, split="test") for i in range(100))
    tasks = {("math500", "test"): TaskData("math500", "test", "math500", prompts, ())}
    measured = Measured({("L4", "math500"): 1000.0}, 600.0, None, None, "not measured")
    cells = project(config, models, tasks, DOMAINS, samples, measured, RATES).cells
    assert sorted(zip(cells.model, cells.decoder, strict=True)) == [
        ("olmo3_7b_instruct/rlvr", "deployed"),
        ("olmo3_7b_instruct/rlvr", "native"),
        ("tulu3_8b/sft", "deployed"),
    ]
