"""Runner behaviour with fake services: records, layout, resume, limit, control format, usage."""

from pathlib import Path

import numpy as np
import pytest

from fakes import N_EVAL_PROMPTS, PROMPTS, SHA, Harness
from homog.generate.cli import main as cli_main
from homog.generate.config import ExperimentConfig, load_experiment
from homog.generate.plan import resolve_model
from homog.generate.records import VOLATILE_FIELDS
from homog.generate.runner import (
    Registries,
    RunOptions,
    load_registries,
    plan_model,
    run_experiment,
    select_tasks,
)
from homog.generate.shards import (
    MANIFEST,
    FingerprintMismatchError,
    read_jsonl,
    read_npz,
    token_arrays,
)
from homog.generate.usage import USAGE_FILE, read_usage

REPO_ROOT = Path(__file__).resolve().parents[1]
REGS = load_registries(REPO_ROOT / "configs")

# Fields CLAUDE.md requires in every generation record.
REQUIRED_FIELDS = {
    "model_id",
    "revision",
    "resolved_sha",
    "lineage",
    "stage",
    "task",
    "prompt_id",
    "sample_idx",
    "decoding",
    "seed",
    "text",
    "n_tokens",
    "finish_reason",
    "entropy",
    "timing",
    "backend",
    "library_versions",
}


def config(**over: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "name": "unit",
        "backend": "transformers",
        "seed": 7,
        "k": 3,
        "max_new_tokens": 16,
        "shard_size": 2,
        "decoders": ["native", "deployed"],
        "models": [{"lineage": "cpu_smoke", "stage": "smoke"}],
        "tasks": [{"task": "math500"}, {"task": "noveltybench", "n_prompts": 4}],
    }
    return ExperimentConfig.model_validate({**base, **over})


def all_records(root: Path) -> list[dict]:
    return [r for f in sorted(root.rglob("shard_*.jsonl")) for r in read_jsonl(f)]


def stable(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in VOLATILE_FIELDS}


def test_run_writes_complete_records_then_is_a_no_op(tmp_path: Path) -> None:
    h = Harness()
    (res,) = run_experiment(config(), REGS, h.services(), tmp_path)
    # math500: 5 prompts -> 3 shards; noveltybench: 4 prompts -> 2 shards; x 2 decoders
    assert (res.n_shards, res.n_new_shards) == (10, 10)
    recs = all_records(tmp_path)
    assert len(recs) == (5 + 4) * 2 * 3
    assert all(r.keys() >= REQUIRED_FIELDS for r in recs)
    r = recs[0]
    assert r["resolved_sha"] == SHA and r["lineage"] == "cpu_smoke" and r["base_seed"] == 7
    assert r["stage_kind"] == "test" and r["prompt_format"] == "chat" and r["n_shots"] == 0
    assert r["decoding"]["stop_token_ids"] == [0] and r["entropy"]["threshold"] == 1.0
    assert {r["decoding"]["name"] for r in recs} == {"native", "deployed"}
    assert h.backends[0].closed
    unit = tmp_path / "unit" / "Qwen__Qwen2.5-0.5B-Instruct@7ae557604adf"
    assert sorted(p.name for p in unit.iterdir()) == ["math500", "noveltybench"]
    assert (unit / "math500" / "native" / "shard_0002.jsonl").exists()
    assert len(list(unit.rglob("inputs.jsonl"))) == 2 and len(list(unit.rglob(MANIFEST))) == 4

    h2 = Harness()
    (res2,) = run_experiment(config(), REGS, h2.services(), tmp_path)
    assert res2.n_new_shards == 0
    assert h2.backends == [] and h2.encoders == 0  # nothing loaded on a finished run


def test_fewshot_exemplars_are_excluded_from_evaluation(tmp_path: Path) -> None:
    tasks = select_tasks(config(), REGS, Harness().services())
    math = tasks[("math500", "test")]
    shot_ids = set(PROMPTS.get("math500").base_fewshot.shot_ids)
    assert len(math.prompts) == N_EVAL_PROMPTS and not shot_ids & {p.id for p in math.prompts}
    assert len(math.exemplars) == 3 and math.exemplars[0].response.startswith("solution of")
    novelty = tasks[("noveltybench", "curated")]
    assert novelty.dir_name == "noveltybench" and len(novelty.exemplars) == 3


def test_token_stats_rows_line_up_with_records(tmp_path: Path) -> None:
    run_experiment(config(decoders=["native"]), REGS, Harness().services(), tmp_path)
    shard = next(tmp_path.rglob("math500/native/shard_0000.jsonl"))
    arrays = read_npz(shard.with_suffix(".npz"))
    for i, r in enumerate(read_jsonl(shard)):
        assert r["token_stats_row"] == i
        row = token_arrays(arrays, i)
        assert len(row["entropy"]) == r["n_tokens"] == r["entropy"]["n_positions"]
        assert float(row["entropy"].astype(np.float64).mean()) == pytest.approx(
            r["entropy"]["mean"], abs=2e-3
        )


def test_base_format_control_runs_both_formats_in_separate_dirs(tmp_path: Path) -> None:
    models = [{"lineage": "cpu_smoke", "stage": "smoke", "base_format_control": True}]
    (res,) = run_experiment(config(models=models), REGS, Harness().services(), tmp_path)
    assert res.n_shards == 20
    slug = "Qwen__Qwen2.5-0.5B-Instruct@7ae557604adf"
    assert sorted(p.name for p in (tmp_path / "unit").iterdir()) == [slug, f"{slug}~base_fewshot"]
    recs = all_records(tmp_path)
    fewshot = [r for r in recs if r["prompt_format"] == "base_fewshot"]
    assert len(fewshot) == len(recs) // 2 and {r["n_shots"] for r in fewshot} == {3}
    inputs = read_jsonl(tmp_path / "unit" / f"{slug}~base_fewshot" / "math500" / "inputs.jsonl")
    assert inputs[0]["input_text"].startswith("Problem:\nshot test/precalculus/807.json")
    # Same prompts, same seeds; only the input differs.
    chat = {(r["prompt_id"], r["sample_idx"], r["decoding"]["name"]): r["seed"] for r in recs}
    assert all(
        chat[(r["prompt_id"], r["sample_idx"], r["decoding"]["name"])] == r["seed"] for r in fewshot
    )


def test_resume_after_crash_finishes_only_missing_shards(tmp_path: Path) -> None:
    crashed, clean = tmp_path / "crashed", tmp_path / "clean"
    crash = Harness(fail_on_call=4)
    with pytest.raises(RuntimeError, match="disconnect"):
        run_experiment(config(), REGS, crash.services(), crashed)
    assert crash.backends[0].closed and crash.purged == []  # never purge after a failure
    resumed = Harness()
    (res,) = run_experiment(config(), REGS, resumed.services(), crashed)
    assert res.n_new_shards == 10 - 3
    assert resumed.backends[0].calls == 7
    run_experiment(config(), REGS, Harness().services(), clean)
    # Same samples as an uninterrupted run: seeds do not depend on when a shard ran.
    assert sorted(map(str, map(stable, all_records(crashed)))) == sorted(
        map(str, map(stable, all_records(clean)))
    )
    events = [e["event"] for e in read_usage(crashed / USAGE_FILE)]
    assert events.count("model") == 2 and events.count("shard") == 10


def test_limit_then_full_run_extends_the_same_units(tmp_path: Path) -> None:
    cfg = config(decoders=["native"], tasks=[{"task": "math500"}])
    run_experiment(cfg, REGS, Harness().services(), tmp_path, opts=RunOptions(limit=3))
    assert len(all_records(tmp_path)) == 3 * 3  # shard 0 (2 prompts) + shard 1 (1 prompt)
    h = Harness()
    (res,) = run_experiment(cfg, REGS, h.services(), tmp_path)
    # Shard 1 held only the first of its 2 prompts, so it is redone; shard 2 is new.
    assert res.n_new_shards == 2 and h.backends[0].calls == 2
    recs = all_records(tmp_path)
    assert len(recs) == 5 * 3
    assert len({(r["prompt_id"], r["sample_idx"]) for r in recs}) == len(recs)  # no duplicates
    h2 = Harness()
    (res2,) = run_experiment(cfg, REGS, h2.services(), tmp_path, opts=RunOptions(limit=1))
    assert res2.n_new_shards == 0 and h2.backends == []  # a prefix of done work is done


def test_changed_settings_refuse_to_mix_with_existing_shards(tmp_path: Path) -> None:
    run_experiment(config(), REGS, Harness().services(), tmp_path)
    with pytest.raises(FingerprintMismatchError, match="k"):
        run_experiment(config(k=5), REGS, Harness().services(), tmp_path)


def test_usage_log_and_cache_purge(tmp_path: Path) -> None:
    h = Harness()
    (res,) = run_experiment(config(), REGS, h.services(), tmp_path)
    assert h.purged == [("Qwen/Qwen2.5-0.5B-Instruct", SHA)] and res.freed_bytes == 123
    rows = read_usage(tmp_path / USAGE_FILE)
    assert [e["event"] for e in rows] == ["model_load"] + ["shard"] * 10 + ["model"]
    shard, model = rows[1], rows[-1]
    assert shard["gpu_name"] == "NVIDIA L4" and shard["units_per_hour"] == 1.71
    assert shard["output_tokens"] > 0 and shard["tokens_per_s"] > 0
    assert shard["est_units"] == pytest.approx(shard["wall_s"] / 3600 * 1.71, rel=1e-6)
    assert model["status"] == "ok" and model["n_new_shards"] == 10 and model["freed_bytes"] == 123
    assert model["output_tokens"] == sum(e["output_tokens"] for e in rows if e["event"] == "shard")
    (tmp_path / USAGE_FILE).open("a").write('{"torn": ')  # a killed session's last line
    assert len(read_usage(tmp_path / USAGE_FILE)) == len(rows)

    keep = Harness()
    run_experiment(
        config(), REGS, keep.services(), tmp_path / "b", opts=RunOptions(keep_cache=True)
    )
    assert keep.purged == []


def test_a_model_runs_only_its_own_decoders(tmp_path: Path) -> None:
    cfg = config(models=[{"lineage": "cpu_smoke", "stage": "smoke", "decoders": ["deployed"]}])
    run_experiment(cfg, REGS, Harness().services(), tmp_path)
    recs = all_records(tmp_path)
    assert recs and {r["decoding"]["name"] for r in recs} == {"deployed"}
    assert not list(tmp_path.rglob("native"))  # no unit directory for the other decoder


def test_dry_run_plan_writes_nothing(tmp_path: Path) -> None:
    cfg = config()
    services = Harness().services()
    tasks = select_tasks(cfg, REGS, services)
    plan = plan_model(cfg, cfg.models[0], REGS, services, tmp_path, tasks, dry_run=True)
    assert (plan.n_shards, len(plan.pending)) == (10, 10)
    assert not any(tmp_path.rglob("*"))


def test_cli_filters_select_models_tasks_and_decoders(tmp_path: Path, capsys) -> None:
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        "name: cli\nbackend: transformers\nseed: 1\nk: 2\nshard_size: 2\n"
        "decoders: [native, deployed]\n"
        "models:\n  - {lineage: cpu_smoke, stage: smoke}\n"
        "tasks:\n  - {task: math500}\n  - {task: noveltybench, n_prompts: 2}\n"
    )
    h = Harness()
    argv = [
        "--config", str(cfg_path), "--config-dir", str(REPO_ROOT / "configs"),
        "--output-root", str(tmp_path / "out"),
    ]  # fmt: skip
    assert cli_main([*argv, "--dry-run"], make_services=h.services) == 0
    assert "pending 8/8 shards" in capsys.readouterr().out  # math 3 + novelty 1, x 2
    assert not (tmp_path / "out").exists()
    run = ["--model", "cpu_smoke/smoke", "--task", "noveltybench", "--decoding", "deployed"]
    assert cli_main([*argv, *run, "--limit", "1"], make_services=h.services) == 0
    recs = all_records(tmp_path / "out")
    assert {(r["task"], r["decoding"]["name"]) for r in recs} == {("noveltybench", "deployed")}
    assert len(recs) == 1 * 2
    assert h.purged  # no --keep-cache and the YAML does not keep it
    with pytest.raises(SystemExit, match="unknown --model"):
        cli_main([*argv, "--model", "nope"], make_services=h.services)
    with pytest.raises(ValueError, match="unknown task"):
        cli_main([*argv, "--task", "gsm8k"], make_services=h.services)


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml")))
def test_repo_experiments_resolve_against_the_registries(path: Path) -> None:
    cfg = load_experiment(path)
    regs: Registries = REGS
    for ref in cfg.models:
        resolve_model(ref, regs.models)
    for name in cfg.decoders:
        regs.decoders.get(name)
    for t in cfg.tasks:
        regs.datasets.get(t.task).split_file(t.split)
        regs.prompts.get(t.task)


def test_run_summary_counts_truncation_and_throughput(tmp_path: Path) -> None:
    from homog.analysis.run_summary import load_records, summarize_records

    run_experiment(config(), REGS, Harness().services(), tmp_path)
    (tmp_path / "unit" / "orphan").mkdir()
    (tmp_path / "unit" / "orphan" / "shard_0000.jsonl").write_text('{"not": "listed"}\n')
    table = summarize_records(load_records(tmp_path / "unit"))
    assert len(table) == 2 * 2  # 2 tasks x 2 decoders, one model, one format
    assert set(table["samples"]) == {5 * 3, 4 * 3}
    assert (table["truncated_rate"] == 0).all() and (table["tokens_per_s"] > 0).all()
