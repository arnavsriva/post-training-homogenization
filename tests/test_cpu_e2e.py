"""The real CPU path: Qwen2.5-0.5B-Instruct through the HF backend and the real CLI (D-013).

Needs the Hub (or a warm HF cache) and a few minutes: run with `pytest -m network`.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from homog.generate.cli import main as cli_main
from homog.generate.shards import read_jsonl, read_npz, token_arrays
from homog.generate.usage import USAGE_FILE, read_usage
from shard_compare import assert_same_and_complete, run_and_kill

REPO_ROOT = Path(__file__).resolve().parents[1]
SLUG = "Qwen__Qwen2.5-0.5B-Instruct@7ae557604adf"


def _config(path: Path, name: str, body: str) -> Path:
    path.write_text(
        f"name: {name}\nbackend: transformers\nseed: 11\nk: 4\nmax_new_tokens: 24\n"
        "entropy_topk: 20\nkeep_hf_cache: true\ndecoders: [native]\n" + body
    )
    return path


@pytest.mark.network
def test_qwen_end_to_end_three_prompts_k4_both_formats(tmp_path: Path, capsys) -> None:
    cfg = _config(
        tmp_path / "e2e.yaml",
        "e2e",
        "models:\n  - {lineage: cpu_smoke, stage: smoke, base_format_control: true}\n"
        "tasks:\n"
        "  - {task: humanevalplus, n_prompts: 3}\n  - {task: mbppplus, n_prompts: 3}\n"
        "  - {task: math500, n_prompts: 3}\n"
        "  - {task: noveltybench, split: curated, n_prompts: 3}\n",
    )
    out = tmp_path / "out"
    argv = ["--config", str(cfg), "--config-dir", str(REPO_ROOT / "configs")]
    assert cli_main([*argv, "--output-root", str(out)]) == 0
    shards = sorted(out.rglob("shard_*.jsonl"))
    assert len(shards) == 4 * 2  # 4 tasks x 2 formats, one decoder, one shard each
    records = [r for f in shards for r in read_jsonl(f)]
    assert len(records) == 4 * 3 * 4 * 2
    assert {r["prompt_format"] for r in records} == {"chat", "base_fewshot"}
    for f in shards:
        arrays = read_npz(f.with_suffix(".npz"))
        for r in read_jsonl(f):
            assert 0 < r["n_tokens"] <= 24 and r["n_input_tokens"] > 0
            row = token_arrays(arrays, r["token_stats_row"])
            assert len(row["entropy"]) == r["n_tokens"] and row["entropy"].dtype == np.float16
            assert r["entropy"]["exact_mean"] is not None
            assert 0.0 <= r["entropy"]["share_above_threshold"] <= 1.0
    events = read_usage(out / USAGE_FILE)
    assert [e["event"] for e in events] == ["model_load"] + ["shard"] * 8 + ["model"]
    assert events[-1]["status"] == "ok" and events[-1]["output_tokens"] > 0
    capsys.readouterr()
    assert cli_main([*argv, "--output-root", str(out)]) == 0
    assert "0 new of 8 shards" in capsys.readouterr().out  # idempotent


@pytest.mark.network
def test_qwen_killed_midway_resumes_to_the_uninterrupted_shards(tmp_path: Path) -> None:
    cfg = _config(
        tmp_path / "kill.yaml",
        "kill",
        "shard_size: 1\nmodels:\n  - {lineage: cpu_smoke, stage: smoke}\n"
        "tasks:\n  - {task: math500, n_prompts: 3}\n",
    )
    killed, clean = tmp_path / "killed", tmp_path / "clean"
    args = ["--config", str(cfg), "--config-dir", str(REPO_ROOT / "configs")]
    cmd = [sys.executable, "-m", "homog.generate", *args, "--output-root", str(killed)]
    run_and_kill(cmd, killed, 1, 3, timeout_s=600)
    assert cli_main([*args, "--output-root", str(killed)]) == 0  # resume
    assert cli_main([*args, "--output-root", str(clean)]) == 0  # uninterrupted reference
    assert_same_and_complete(killed, clean, {f"kill/{SLUG}/math500/native": 3 * 4})
