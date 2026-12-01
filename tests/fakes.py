"""Deterministic stand-ins for the Hub, tokenizer, backend and GPU, shared by the offline tests.

Also runnable as a script with the CLI's arguments, so a test can start a real subprocess on
fake services and kill it (test_kill_resume.py):
    python tests/fakes.py --config <yaml> --output-root <dir>
FAKE_BACKEND_DELAY_S slows each generate() call so the kill lands mid-run.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from homog.generate.config import ExperimentConfig, load_prompt_registry
from homog.generate.entropy import topk_token_stats
from homog.generate.plan import ModelSpec
from homog.generate.prompting import Message
from homog.generate.runner import Services
from homog.generate.types import GenRequest, GenSample
from homog.generate.usage import DeviceInfo
from homog.models.registry import DatasetEntry
from homog.tasks.prompts import TaskPrompt

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = load_prompt_registry(REPO_ROOT / "configs" / "prompts.yaml")
SHA = "7ae557604adf67be50417f59c2c2f167def9a775"
N_EVAL_PROMPTS = 5


class FakeEncoder:
    has_chat_template = True
    stop_token_ids = (0,)

    def render_chat(self, messages: Sequence[Message]) -> str:
        return f"<user>{messages[0]['content']}</user><assistant>"

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return [ord(c) % 997 + 1 for c in text][-64:]


class FakeBackend:
    name = "fake"

    def __init__(self, fail_on_call: int | None = None, delay_s: float = 0.0) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.delay_s = delay_s
        self.closed = False

    def generate(self, requests: Sequence[GenRequest]) -> list[list[GenSample]]:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("simulated Colab disconnect")
        time.sleep(self.delay_s)
        out = []
        for r in requests:
            samples = []
            for j in range(r.n):
                rng = np.random.default_rng([r.seed, j])
                n_tok = 2 + (r.seed + j) % 3
                stats = topk_token_stats(
                    np.log(rng.dirichlet(np.ones(r.logprobs_topk), size=n_tok)),
                    -rng.random(n_tok),
                )
                text = f"s{r.seed}-{j}-T{r.temperature}-L{len(r.prompt_token_ids)}"
                samples.append(GenSample(text, n_tok, "stop", 0, stats))
            out.append(samples)
        return out

    def library_versions(self) -> dict[str, str]:
        return {"fake": "1"}

    def close(self) -> None:
        self.closed = True


def fake_prompts(entry: DatasetEntry, split: str | None) -> list[TaskPrompt]:
    """N_EVAL_PROMPTS evaluation prompts plus the task's few-shot exemplar prompts."""
    s = split or entry.default_split or "test"
    shots = [
        TaskPrompt(entry.task, s, sid, f"shot {sid}", {"solution": f"solution of {sid}"})
        for sid in PROMPTS.get(entry.task).base_fewshot.shot_ids
    ]
    regular = [
        TaskPrompt(entry.task, s, f"{entry.task}-{i}", f"q{i}") for i in range(N_EVAL_PROMPTS)
    ]
    return shots[:1] + regular + shots[1:]  # exemplars mixed in, as in real data


class Harness:
    def __init__(self, fail_on_call: int | None = None, delay_s: float = 0.0) -> None:
        self.backends: list[FakeBackend] = []
        self.encoders = 0
        self.purged: list[tuple[str, str]] = []
        self.fail_on_call = fail_on_call
        self.delay_s = delay_s

    def services(self, config: ExperimentConfig | None = None) -> Services:
        def make_encoder(model_id: str, sha: str) -> FakeEncoder:
            self.encoders += 1
            return FakeEncoder()

        def make_backend(spec: ModelSpec, sha: str) -> FakeBackend:
            b = FakeBackend(self.fail_on_call, self.delay_s)
            self.backends.append(b)
            return b

        def purge(model_id: str, sha: str) -> int:
            self.purged.append((model_id, sha))
            return 123

        return Services(
            resolve_sha=lambda model_id, rev: SHA,
            load_prompts=fake_prompts,
            make_encoder=make_encoder,
            make_backend=make_backend,
            detect_device=lambda: DeviceInfo("NVIDIA L4", 23034, "test-host"),
            purge_cache=purge,
        )


if __name__ == "__main__":
    from homog.generate.cli import main

    harness = Harness(delay_s=float(os.environ.get("FAKE_BACKEND_DELAY_S", "0")))
    sys.exit(main(sys.argv[1:], make_services=harness.services))
