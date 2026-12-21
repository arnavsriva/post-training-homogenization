import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from homog.generate.config import (
    DecoderConfig,
    DecoderParams,
    ExperimentConfig,
    ModelRef,
    load_prompt_registry,
)
from homog.generate.entropy import topk_token_stats
from homog.generate.plan import (
    TaskData,
    WorkUnit,
    max_tokens_for,
    prompt_seed,
    resolve_model,
    unit_fingerprint,
)
from homog.generate.prompting import Exemplar
from homog.generate.shards import (
    MANIFEST,
    FingerprintMismatchError,
    completed_shard_files,
    model_slug,
    open_unit,
    read_jsonl,
    read_npz,
    shard_is_complete,
    shard_paths,
    token_arrays,
    write_shard,
)
from homog.models.registry import load_model_registry
from homog.tasks.prompts import Prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS = load_model_registry(REPO_ROOT / "configs" / "models.yaml")
PROMPTS = load_prompt_registry(REPO_ROOT / "configs" / "prompts.yaml")
SHA = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
NATIVE = DecoderConfig(
    name="native", params=DecoderParams(temperature=1, top_p=1, top_k=0, min_p=0)
)


def test_model_slugs_and_format_suffix() -> None:
    assert model_slug("allenai/Olmo-3-1025-7B", SHA) == "allenai__Olmo-3-1025-7B@a81bae42db39"
    assert model_slug("allenai/Olmo-3-7B-Instruct", "step_050").endswith("@step_050")
    sft = resolve_model(ModelRef(lineage="tulu3_8b", stage="sft", base_format_control=True), MODELS)
    assert sft.formats == ("chat", "base_fewshot")
    assert sft.slug_for("chat") == sft.slug
    assert sft.slug_for("base_fewshot") == f"{sft.slug}~base_fewshot"
    base = resolve_model(ModelRef(lineage="tulu3_8b", stage="base"), MODELS)
    assert base.slug_for("base_fewshot") == base.slug  # native format: no suffix


def _stats(n: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    return [
        topk_token_stats(np.log(rng.dirichlet(np.ones(4), size=t)), -rng.random(t), rng.random(t))
        for t in range(1, n + 1)
    ]


def test_shard_files_manifest_and_completeness(tmp_path: Path) -> None:
    manifest = open_unit(tmp_path, {"k": 2})
    assert (tmp_path / MANIFEST).exists() and manifest["shards"] == {}
    rows = [{"a": 1, "t": "é"}, {"a": 2}, {"a": 3}]
    stats = _stats(3, 0)
    assert not shard_is_complete(tmp_path, manifest, 0, ["p0"])
    write_shard(tmp_path, manifest, 0, ["p0", "p1"], rows, stats, "now")
    jsonl, npz = shard_paths(tmp_path, 0)
    assert (jsonl.name, npz.name) == ("shard_0000.jsonl", "shard_0000.npz")
    assert read_jsonl(jsonl) == rows
    arrays = read_npz(npz)
    assert arrays["entropy"].dtype == np.float16 and list(arrays["offsets"]) == [0, 1, 3, 6]
    row2 = token_arrays(arrays, 2)
    np.testing.assert_allclose(row2["entropy"], stats[2].entropy, rtol=2e-3, atol=2e-3)
    assert set(row2) == {"entropy", "tail_mass", "sampled_logprob", "exact_entropy"}
    reloaded = open_unit(tmp_path, {"k": 2})
    assert shard_is_complete(tmp_path, reloaded, 0, ["p0", "p1"])
    assert shard_is_complete(tmp_path, reloaded, 0, ["p0"])  # a --limit run plans a prefix
    assert not shard_is_complete(tmp_path, reloaded, 0, ["p1"])
    assert not shard_is_complete(tmp_path, reloaded, 0, ["p0", "p1", "p2"])
    assert not shard_is_complete(tmp_path, reloaded, 1, ["p2"])
    assert completed_shard_files(tmp_path) == [jsonl]
    assert not any(p.name.startswith(".") for p in tmp_path.iterdir())  # no temp files left
    jsonl.write_bytes(jsonl.read_bytes()[:-3])  # truncated shard
    assert not shard_is_complete(tmp_path, reloaded, 0, ["p0", "p1"])
    npz.unlink()
    write_shard(tmp_path, reloaded, 0, ["p0", "p1"], rows, stats, "now")
    assert shard_is_complete(tmp_path, reloaded, 0, ["p0", "p1"])


def test_shard_without_token_stats_has_no_npz(tmp_path: Path) -> None:
    manifest = open_unit(tmp_path, {"k": 1})
    write_shard(tmp_path, manifest, 3, ["p"], [{"a": 1}], None, "now")
    assert not shard_paths(tmp_path, 3)[1].exists()
    assert shard_is_complete(tmp_path, manifest, 3, ["p"])
    with pytest.raises(ValueError):
        write_shard(tmp_path, manifest, 4, ["p"], [{"a": 1}], _stats(2, 1), "now")


def test_unit_manifest_guards_against_mixed_settings(tmp_path: Path) -> None:
    unit = tmp_path / "unit"
    open_unit(unit, {"k": 16}, create=False)
    assert not (unit / MANIFEST).exists()
    m = open_unit(unit, {"k": 16, "seed": 1})
    assert open_unit(unit, {"k": 16, "seed": 1})["fingerprint_hash"] == m["fingerprint_hash"]
    with pytest.raises(FingerprintMismatchError, match="seed"):
        open_unit(unit, {"k": 16, "seed": 2})
    assert json.loads((unit / MANIFEST).read_text())["version"] == 2


def test_resolve_stage_refs() -> None:
    think = resolve_model(
        ModelRef(lineage="olmo3_7b_instruct", stage="sft_think_warmstart"), MODELS
    )
    # reasoning_chat, no closed-think prefill (D-070, superseding Q-008's proposal)
    assert think.assistant_prefill == "" and think.formats == ("reasoning_chat",)
    assert think.kind == "sft" and think.prefill_for("base_fewshot") == ""
    assert set(think.roles) == {"olmo3_7b_instruct/sft_think_warmstart", "olmo3_7b_think/sft"}
    base = resolve_model(ModelRef(lineage="tulu3_8b", stage="base"), MODELS)
    assert (base.kind, base.native_format, base.formats) == (
        "base",
        "base_fewshot",
        ("base_fewshot",),
    )
    rl = resolve_model(ModelRef(lineage="olmo3_7b_instruct", stage="rlvr"), MODELS)
    assert rl.rl_step == 450 and rl.kind == "rlvr"
    sft = ModelRef(lineage="tulu3_8b", stage="sft", prompt_format="base_fewshot")
    assert resolve_model(sft, MODELS).formats == ("base_fewshot",)
    with pytest.raises(ValueError, match="chat-format"):
        resolve_model(ModelRef(lineage="tulu3_8b", stage="base", base_format_control=True), MODELS)
    with pytest.raises(KeyError):
        resolve_model(ModelRef(lineage="tulu3_8b", stage="ppo"), MODELS)


def test_resolve_checkpoint_refs() -> None:
    spec = resolve_model(ModelRef(lineage="olmo3_7b_instruct", checkpoint="step_050"), MODELS)
    assert (spec.stage, spec.kind, spec.revision, spec.rl_step) == ("rlvr", "rlvr", "step_050", 50)
    with pytest.raises(ValueError, match="series_model_id"):
        resolve_model(ModelRef(lineage="olmo3_7b_rlzero", checkpoint="step_100"), MODELS)
    ref = ModelRef(
        lineage="olmo3_7b_rlzero",
        checkpoint="step_0800",
        series_model_id="allenai/Olmo-3-7B-RL-Zero-Math",
    )
    assert resolve_model(ref, MODELS).kind == "rlzero"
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


def test_config_defaults_and_refusals() -> None:
    cfg = ExperimentConfig.model_validate(
        {k: v for k, v in _config().model_dump().items() if k != "shard_size"}
    )
    assert cfg.shard_size == 50 and cfg.entropy_threshold == 1.0 and not cfg.keep_hf_cache
    with pytest.raises(ValidationError):
        _config(vllm={"quantization": "awq"})
    with pytest.raises(ValidationError):
        _config(vllm={"dtype": "float16"})
    with pytest.raises(ValidationError):
        _config(temperature=0.7)
    with pytest.raises(ValidationError, match="listed twice"):
        _config(models=[{"lineage": "cpu_smoke", "stage": "smoke"}] * 2)
    with pytest.raises(ValidationError, match="listed twice"):
        _config(decoders=["native", "native"])


def test_a_model_can_run_a_subset_of_the_decoders() -> None:
    cfg = _config(
        decoders=["native", "deployed"],
        models=[{"lineage": "cpu_smoke", "stage": "smoke", "decoders": ["deployed", "native"]}],
    )
    assert cfg.decoders_for(cfg.models[0]) == ("native", "deployed")  # the experiment's order
    cfg = _config(
        decoders=["native", "deployed"],
        models=[{"lineage": "cpu_smoke", "stage": "smoke", "decoders": ["deployed"]}],
    )
    assert cfg.decoders_for(cfg.models[0]) == ("deployed",)
    assert _config().decoders_for(_config().models[0]) == _config().decoders
    with pytest.raises(ValidationError, match="does not list"):
        _config(models=[{"lineage": "cpu_smoke", "stage": "smoke", "decoders": ["hot"]}])
    with pytest.raises(ValidationError, match="non-empty and unique"):
        _config(models=[{"lineage": "cpu_smoke", "stage": "smoke", "decoders": []}])


def _data(n: int) -> TaskData:
    prompts = tuple(Prompt(f"p{i}", "math500", "q", split="test") for i in range(n))
    shots = tuple(Exemplar(f"s{i}", "a") for i in range(3))
    return TaskData("math500", "test", "math500", prompts, shots)


def test_seeds_shards_limit_and_token_budget() -> None:
    s = prompt_seed(1, "math500", "p1", NATIVE)
    assert s == prompt_seed(1, "math500", "p1", NATIVE)
    hotter = DecoderConfig(
        name="native", params=NATIVE.params.model_copy(update={"temperature": 2})
    )
    deployed = NATIVE.model_copy(update={"name": "deployed"})
    others = {prompt_seed(1, "math500", "p1", d) for d in (hotter, deployed)}
    assert len({s, *others, prompt_seed(2, "math500", "p1", NATIVE)}) == 4
    assert 0 <= s < 2**31 - 1
    unit = WorkUnit(_data(5), "chat", NATIVE)
    assert [(i, len(ps)) for i, ps in unit.shards(2)] == [(0, 2), (1, 2), (2, 1)]
    limited = WorkUnit(_data(5), "chat", NATIVE, limit=3)
    assert [(i, [p.id for p in ps]) for i, ps in limited.shards(2)] == [
        (0, ["p0", "p1"]),
        (1, ["p2"]),
    ]
    assert max_tokens_for(96, _config()) == 4000
    assert max_tokens_for(96, _config(max_new_tokens=512)) == 512
    with pytest.raises(ValueError):
        max_tokens_for(4096, _config())


def test_fingerprint_tracks_everything_that_changes_samples_but_not_limit() -> None:
    formats = PROMPTS.get("math500")
    spec = resolve_model(ModelRef(lineage="cpu_smoke", stage="smoke"), MODELS)
    unit = WorkUnit(_data(3), "chat", NATIVE)
    fp = unit_fingerprint(_config(), spec, SHA, unit, formats)
    assert fp == unit_fingerprint(_config(), spec, SHA, unit, formats)
    assert fp == unit_fingerprint(
        _config(), spec, SHA, WorkUnit(_data(3), "chat", NATIVE, 1), formats
    )
    assert fp["fewshot_prefix_sha256"] is None
    assert fp != unit_fingerprint(_config(k=8), spec, SHA, unit, formats)
    assert fp != unit_fingerprint(_config(entropy_threshold=0.5), spec, SHA, unit, formats)
    assert fp != unit_fingerprint(_config(), spec, "0" * 40, unit, formats)
    assert fp != unit_fingerprint(_config(), spec, SHA, WorkUnit(_data(2), "chat", NATIVE), formats)
    base = unit_fingerprint(
        _config(), spec, SHA, WorkUnit(_data(3), "base_fewshot", NATIVE), formats
    )
    assert base["prompt_format"] == "base_fewshot" and base["fewshot_prefix_sha256"]
    assert base["assistant_prefill"] == ""


def test_a_task_budget_overrides_the_experiments() -> None:
    """Per-task max_new_tokens (D-056): the pilot gives math 2048 and the rest 1024. Without an
    override the fingerprint is what it was, so existing runs resume unchanged."""
    from dataclasses import replace

    from homog.generate.config import TaskRef
    from homog.generate.plan import task_max_new_tokens

    assert TaskRef(task="math500", max_new_tokens=2048).max_new_tokens == 2048
    with pytest.raises(ValidationError):
        TaskRef(task="math500", max_new_tokens=0)
    config = _config(max_new_tokens=1024)
    plain, math = _data(3), replace(_data(3), max_new_tokens=2048)
    assert task_max_new_tokens(config, plain) == 1024 and task_max_new_tokens(config, math) == 2048
    assert max_tokens_for(96, config, math.max_new_tokens) == 2048
    assert max_tokens_for(3000, config, 2048) == 1096  # the context length still caps it
    assert task_max_new_tokens(_config(), plain) is None
    formats = PROMPTS.get("math500")
    spec = resolve_model(ModelRef(lineage="cpu_smoke", stage="smoke"), MODELS)
    fp = unit_fingerprint(config, spec, SHA, WorkUnit(plain, "chat", NATIVE), formats)
    fp_math = unit_fingerprint(config, spec, SHA, WorkUnit(math, "chat", NATIVE), formats)
    assert fp["max_new_tokens"] == config.max_new_tokens == 1024
    assert fp_math["max_new_tokens"] == 2048 and fp != fp_math
