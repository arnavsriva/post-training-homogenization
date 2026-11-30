from pathlib import Path

import pytest
from pydantic import ValidationError

from homog.generate.config import (
    DecoderConfig,
    DecoderParams,
    ExperimentConfig,
    ModelRef,
    load_prompt_registry,
)
from homog.generate.plan import (
    WorkUnit,
    max_tokens_for,
    prompt_seed,
    resolve_model,
    unit_fingerprint,
)
from homog.generate.shards import (
    FingerprintMismatchError,
    ensure_unit_manifest,
    gzip_jsonl,
    model_slug,
    read_jsonl_gz,
    shard_is_complete,
    shard_paths,
    write_shard,
)
from homog.models.registry import load_model_registry
from homog.tasks.prompts import TaskPrompt

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS = load_model_registry(REPO_ROOT / "configs" / "models.yaml")
SHA = "a81bae42db3975be1671e27b9c9a56da1a9f980f"


def test_model_slug() -> None:
    assert model_slug("allenai/Olmo-3-1025-7B", SHA) == "allenai__Olmo-3-1025-7B@a81bae42db39"
    assert model_slug("allenai/Olmo-3-7B-Instruct", "step_050").endswith("@step_050")


def test_shard_roundtrip_and_completeness(tmp_path: Path) -> None:
    rows = [{"a": 1, "t": "é"}, {"a": 2}]
    assert gzip_jsonl(rows) == gzip_jsonl(rows)  # deterministic bytes
    assert not shard_is_complete(tmp_path, 0, "h", 2)
    write_shard(tmp_path, 0, rows, "h")
    assert read_jsonl_gz(shard_paths(tmp_path, 0)[0]) == rows
    assert shard_is_complete(tmp_path, 0, "h", 2)
    assert not shard_is_complete(tmp_path, 0, "other", 2)
    assert not shard_is_complete(tmp_path, 0, "h", 3)
    assert not any(p.name.startswith(".") for p in tmp_path.iterdir())  # no temp files left
    shard, done = shard_paths(tmp_path, 0)
    shard.write_bytes(shard.read_bytes()[:-3])  # truncated shard
    assert not shard_is_complete(tmp_path, 0, "h", 2)
    done.write_text("{not json")
    assert not shard_is_complete(tmp_path, 0, "h", 2)


def test_unit_manifest_guards_against_mixed_settings(tmp_path: Path) -> None:
    unit = tmp_path / "unit"
    ensure_unit_manifest(unit, {"k": 16}, create=False)
    assert not (unit / "_unit.json").exists()
    h = ensure_unit_manifest(unit, {"k": 16, "seed": 1})
    assert ensure_unit_manifest(unit, {"k": 16, "seed": 1}) == h
    with pytest.raises(FingerprintMismatchError, match="seed"):
        ensure_unit_manifest(unit, {"k": 16, "seed": 2})


def test_resolve_stage_refs() -> None:
    think = resolve_model(
        ModelRef(lineage="olmo3_7b_instruct", stage="sft_think_warmstart"), MODELS
    )
    assert think.assistant_prefill == "\n</think>\n" and think.prompt_format == "chat"
    assert set(think.roles) == {"olmo3_7b_instruct/sft_think_warmstart", "olmo3_7b_think/sft"}
    base = resolve_model(ModelRef(lineage="tulu3_8b", stage="base"), MODELS)
    assert base.prompt_format == "plain"
    rl = resolve_model(ModelRef(lineage="olmo3_7b_instruct", stage="rlvr"), MODELS)
    assert rl.rl_step == 450
    sft = ModelRef(lineage="tulu3_8b", stage="sft", prompt_format="plain")
    assert resolve_model(sft, MODELS).prompt_format == "plain"
    with pytest.raises(KeyError):
        resolve_model(ModelRef(lineage="tulu3_8b", stage="ppo"), MODELS)


def test_resolve_checkpoint_refs() -> None:
    spec = resolve_model(ModelRef(lineage="olmo3_7b_instruct", checkpoint="step_050"), MODELS)
    assert (spec.stage, spec.revision, spec.rl_step) == ("rlvr", "step_050", 50)
    with pytest.raises(ValueError, match="series_model_id"):
        resolve_model(ModelRef(lineage="olmo3_7b_rlzero", checkpoint="step_100"), MODELS)
    ref = ModelRef(
        lineage="olmo3_7b_rlzero",
        checkpoint="step_0800",
        series_model_id="allenai/Olmo-3-7B-RL-Zero-Math",
    )
    assert resolve_model(ref, MODELS).stage == "rlzero_math"
    with pytest.raises(ValueError, match="does not match"):
        resolve_model(ModelRef(lineage="olmo3_7b_instruct", checkpoint="main"), MODELS)
    with pytest.raises(ValidationError):
        ModelRef(lineage="x", stage="a", checkpoint="step_1")


def _config(**over: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "name": "t",
        "backend": "vllm",
        "seed": 1,
        "k": 4,
        "max_new_tokens": None,
        "max_model_len": 4096,
        "shard_size": 2,
        "decoders": ["native"],
        "models": [{"lineage": "cpu_smoke", "stage": "smoke"}],
        "tasks": [{"task": "math500"}],
    }
    return ExperimentConfig.model_validate({**base, **over})


def test_config_forbids_quantization_and_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        _config(vllm={"quantization": "awq"})
    with pytest.raises(ValidationError):
        _config(vllm={"dtype": "float16"})
    with pytest.raises(ValidationError):
        _config(temperature=0.7)


def test_seeds_shards_and_token_budget() -> None:
    s = prompt_seed(1, "math500", "p1", "native")
    assert s == prompt_seed(1, "math500", "p1", "native")
    assert (
        len(
            {
                s,
                prompt_seed(1, "math500", "p1", "deployed"),
                prompt_seed(2, "math500", "p1", "native"),
            }
        )
        == 3
    )
    assert 0 <= s < 2**31 - 1
    prompts = tuple(TaskPrompt("math500", "test", f"p{i}", "q") for i in range(5))
    dec = DecoderConfig(
        name="native", params=DecoderParams(temperature=1, top_p=1, top_k=0, min_p=0)
    )
    unit = WorkUnit("math500", "test", dec, prompts)
    assert [(i, len(ps)) for i, ps in unit.shards(2)] == [(0, 2), (1, 2), (2, 1)]
    assert max_tokens_for(96, _config()) == 4000
    assert max_tokens_for(96, _config(max_new_tokens=512)) == 512
    with pytest.raises(ValueError):
        max_tokens_for(4096, _config())


def test_fingerprint_tracks_everything_that_changes_samples() -> None:
    formats = load_prompt_registry(REPO_ROOT / "configs" / "prompts.yaml").get("math500")
    spec = resolve_model(ModelRef(lineage="cpu_smoke", stage="smoke"), MODELS)
    prompts = tuple(TaskPrompt("math500", "test", f"p{i}", "q") for i in range(3))
    dec = DecoderConfig(
        name="native", params=DecoderParams(temperature=1, top_p=1, top_k=0, min_p=0)
    )
    unit = WorkUnit("math500", "test", dec, prompts)
    fp = unit_fingerprint(_config(), spec, SHA, unit, formats)
    assert fp == unit_fingerprint(_config(), spec, SHA, unit, formats)
    assert fp != unit_fingerprint(_config(k=8), spec, SHA, unit, formats)
    assert fp != unit_fingerprint(_config(), spec, "0" * 40, unit, formats)
    assert fp != unit_fingerprint(
        _config(), spec, SHA, WorkUnit("math500", "test", dec, prompts[:2]), formats
    )
