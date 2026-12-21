"""The jobs of an experiment: generate, then verify, then metrics, per model (D-055)."""

from __future__ import annotations

from pathlib import Path

from homog.generate.cli import default_config_dir
from homog.generate.config import ExperimentConfig, ModelRef, load_experiment
from homog.generate.plan import resolve_model
from homog.jobs.queue import Job, Resource
from homog.models.registry import load_model_registry


def model_key(ref: ModelRef) -> str:
    """What every stage CLI's --model takes: lineage/stage or lineage/<checkpoint>."""
    return f"{ref.lineage}/{ref.stage or ref.checkpoint}"


def generation_resource(config: ExperimentConfig) -> Resource:
    if config.backend == "vllm" or config.transformers.device.startswith("cuda"):
        return "gpu"
    return "cpu"


def experiment_jobs(config_path: Path, repo_root: Path) -> list[Job]:
    """One generate job per model (one model load covers all its tasks and decoders), then one
    verify and one metrics job per model, each waiting for the one before it.

    Generate jobs come first in the list, so a GPU session works through every model before it
    spends GPU time on CPU work.
    """
    config = load_experiment(config_path)
    models = load_model_registry(default_config_dir(config_path) / "models.yaml")
    rel = config_path.resolve().relative_to(repo_root.resolve()).as_posix()
    gen, ver, met = [], [], []
    for ref in config.models:
        key = model_key(ref)
        spec = resolve_model(ref, models)
        common = {"experiment": rel, "model": key}
        g = Job(
            id=f"{config.name}/generate/{key}",
            kind="generate",
            resource=generation_resource(config),
            large_model=spec.kind != "test",
            **common,
        )
        v = Job(id=f"{config.name}/verify/{key}", kind="verify", resource="cpu",
                after=(g.id,), **common)  # fmt: skip
        m = Job(id=f"{config.name}/metrics/{key}", kind="metrics", resource="cpu",
                after=(v.id,), **common)  # fmt: skip
        gen.append(g)
        ver.append(v)
        met.append(m)
    return [*gen, *ver, *met]
