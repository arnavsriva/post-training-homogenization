"""End-to-end runner behaviour with fake services: records, resume, idempotence."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from homog.generate.config import ExperimentConfig, load_experiment
from homog.generate.entropy import summarize
from homog.generate.plan import ModelSpec, resolve_model
from homog.generate.prompting import Message
from homog.generate.runner import Registries, Services, load_registries, plan_model, run_experiment
from homog.generate.shards import FingerprintMismatchError, read_jsonl_gz
from homog.generate.types import GenRequest, GenSample
from homog.models.registry import DatasetEntry
from homog.tasks.prompts import TaskPrompt

REPO_ROOT = Path(__file__).resolve().parents[1]
REGS = load_registries(REPO_ROOT / "configs")
SHA = "7ae557604adf67be50417f59c2c2f167def9a775"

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


class FakeEncoder:
    has_chat_template = True
    stop_token_ids = (0,)

    def render_chat(self, messages: Sequence[Message]) -> str:
        return f"<user>{messages[0]['content']}</user><assistant>"

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return [ord(c) % 997 + 1 for c in text][:64]


class FakeBackend:
    name = "fake"

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.closed = False

    def generate(self, requests: Sequence[GenRequest]) -> list[list[GenSample]]:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("simulated Colab disconnect")
        ent = summarize([[-0.1, -2.5]] * 3, 2, [-0.1, -0.1, -0.1])
        return [
            [GenSample(f"s{r.seed}-{j}-T{r.temperature}", 3, "stop", 0, ent) for j in range(r.n)]
            for r in requests
        ]

    def library_versions(self) -> dict[str, str]:
        return {"fake": "1"}

    def close(self) -> None:
        self.closed = True


class Harness:
    def __init__(self, fail_on_call: int | None = None) -> None:
        self.backends: list[FakeBackend] = []
        self.encoders = 0
        self.fail_on_call = fail_on_call

    def services(self) -> Services:
        def load_prompts(entry: DatasetEntry, split: str | None) -> list[TaskPrompt]:
            s = split or "test"
            return [TaskPrompt(entry.task, s, f"{entry.task}-{i}", f"q{i}") for i in range(5)]

        def make_encoder(model_id: str, sha: str) -> FakeEncoder:
            self.encoders += 1
            return FakeEncoder()

        def make_backend(spec: ModelSpec, sha: str) -> FakeBackend:
            b = FakeBackend(self.fail_on_call)
            self.backends.append(b)
            return b

        return Services(
            resolve_sha=lambda model_id, rev: SHA,
            load_prompts=load_prompts,
            make_encoder=make_encoder,
            make_backend=make_backend,
        )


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
    return [r for f in sorted(root.rglob("shard_*.jsonl.gz")) for r in read_jsonl_gz(f)]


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
    assert r["decoding"]["stop_token_ids"] == [0] and r["entropy"]["n_positions"] == 3
    assert {r["decoding"]["name"] for r in recs} == {"native", "deployed"}
    assert h.backends[0].closed
    assert len(list((tmp_path / "unit").rglob("inputs.jsonl.gz"))) == 2

    h2 = Harness()
    (res2,) = run_experiment(config(), REGS, h2.services(), tmp_path)
    assert res2.n_new_shards == 0
    assert h2.backends == [] and h2.encoders == 0  # nothing loaded on a finished run


def test_resume_after_crash_finishes_only_missing_shards(tmp_path: Path) -> None:
    crashed, clean = tmp_path / "crashed", tmp_path / "clean"
    crash = Harness(fail_on_call=4)
    with pytest.raises(RuntimeError, match="disconnect"):
        run_experiment(config(), REGS, crash.services(), crashed)
    assert crash.backends[0].closed
    resumed = Harness()
    (res,) = run_experiment(config(), REGS, resumed.services(), crashed)
    assert res.n_new_shards == 10 - 3
    assert resumed.backends[0].calls == 7
    run_experiment(config(), REGS, Harness().services(), clean)

    def key(r: dict) -> tuple:
        return (r["task"], r["decoding"]["name"], r["prompt_id"], r["sample_idx"], r["text"])

    # Same samples as an uninterrupted run: seeds do not depend on when a shard ran.
    assert sorted(map(key, all_records(crashed))) == sorted(map(key, all_records(clean)))


def test_changed_settings_refuse_to_mix_with_existing_shards(tmp_path: Path) -> None:
    run_experiment(config(), REGS, Harness().services(), tmp_path)
    with pytest.raises(FingerprintMismatchError, match="k"):
        run_experiment(config(k=5), REGS, Harness().services(), tmp_path)


def test_dry_run_plan_writes_nothing(tmp_path: Path) -> None:
    cfg = config()
    from homog.generate.runner import select_prompts

    services = Harness().services()
    prompts = select_prompts(cfg, REGS, services)
    plan = plan_model(cfg, cfg.models[0], REGS, services, tmp_path, prompts, dry_run=True)
    assert (plan.n_shards, len(plan.pending)) == (10, 10)
    assert not any(tmp_path.rglob("*"))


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
    table = summarize_records(load_records(tmp_path / "unit"))
    assert len(table) == 2 * 2  # 2 tasks x 2 decoders, one model
    assert set(table["samples"]) == {5 * 3, 4 * 3}
    assert (table["mean_tokens"] == 3).all() and (table["truncated_rate"] == 0).all()
    assert (table["tokens_per_s"] > 0).all()
