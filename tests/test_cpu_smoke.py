"""The real CPU path: Qwen2.5-0.5B-Instruct through the transformers backend (D-013).

Needs the Hub (or a warm cache) and about a minute: run with `pytest -m network`.
"""

from pathlib import Path

import pytest

from homog.generate.config import load_experiment
from homog.generate.runner import default_services, load_registries, run_experiment
from homog.generate.shards import read_jsonl_gz

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.network
def test_cpu_smoke_generates_then_resumes_as_a_no_op(tmp_path: Path) -> None:
    config = load_experiment(REPO_ROOT / "configs" / "experiments" / "smoke_cpu.yaml")
    config = config.model_copy(update={"k": 2, "max_new_tokens": 8, "decoders": ("native",)})
    regs = load_registries(REPO_ROOT / "configs")
    services = default_services(config)
    (first,) = run_experiment(config, regs, services, tmp_path)
    assert first.n_new_shards == first.n_shards > 0
    records = [r for f in tmp_path.rglob("shard_*.jsonl.gz") for r in read_jsonl_gz(f)]
    assert len(records) == 8 * 2  # 4 tasks x 2 prompts x k
    assert all(0 < r["n_tokens"] <= 8 and r["entropy"]["exact_mean"] is not None for r in records)
    (second,) = run_experiment(config, regs, services, tmp_path)
    assert second.n_new_shards == 0
