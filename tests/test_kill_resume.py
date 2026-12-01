"""Kill a real generation process midway (SIGKILL, as when Colab drops a session), restart it,
and check the shards equal an uninterrupted run's, with no duplicate samples. Offline: the
process runs the real CLI on the fake services of tests/fakes.py."""

import sys
from pathlib import Path

from fakes import Harness
from homog.generate.cli import main as cli_main
from shard_compare import assert_same_and_complete, run_and_kill

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKES = Path(__file__).resolve().parent / "fakes.py"
CONFIG = """\
name: kill
backend: transformers
seed: 3
k: 3
shard_size: 1
decoders: [native]
models:
  - {lineage: cpu_smoke, stage: smoke}
tasks:
  - {task: math500}
  - {task: noveltybench, n_prompts: 2}
"""
UNIT = "kill/Qwen__Qwen2.5-0.5B-Instruct@7ae557604adf/{}/native"


def test_killed_run_resumes_to_the_same_shards_without_duplicates(tmp_path: Path) -> None:
    cfg = tmp_path / "kill.yaml"
    cfg.write_text(CONFIG)
    killed, clean = tmp_path / "killed", tmp_path / "clean"
    common = ["--config", str(cfg), "--config-dir", str(REPO_ROOT / "configs")]
    cmd = [sys.executable, str(FAKES), *common, "--output-root", str(killed)]
    # 7 shards (math500: 5 prompts, noveltybench: 2), ~0.25 s each; kill after the second.
    run_and_kill(cmd, killed, 2, 7, timeout_s=60, env={"FAKE_BACKEND_DELAY_S": "0.25"})
    resumed = Harness()
    assert cli_main([*common, "--output-root", str(killed)], make_services=resumed.services) == 0
    assert 0 < resumed.backends[0].calls < 7  # only the missing shards ran
    assert cli_main([*common, "--output-root", str(clean)], make_services=Harness().services) == 0
    assert_same_and_complete(
        killed,
        clean,
        {UNIT.format("math500"): 5 * 3, UNIT.format("noveltybench"): 2 * 3},
    )
