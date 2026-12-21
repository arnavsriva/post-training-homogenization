"""A CPU copy of a queue plan with every checkpoint replaced by the tiny test model (D-068).

`python -m homog.jobs smoke --plan configs/queue.yaml --limit 2` writes the copy under
<dir>/configs/ and queues it under <dir>/out/, so the whole queue (generation, reuse copies,
verification, sanity checks, metrics, the status report) runs end to end on a laptop before
any GPU time is spent. Each stage keeps its lineage, stage, kind, prompt format and prefill, so
the same prompt formats and job dependencies are exercised; only the weights differ, and every
stage gets its own output directory (`label`). Experiments switch to the transformers backend on
CPU with a short output budget. Model-card numbers never match the tiny model, so the sanity
checks report rates only.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml

from homog.models.hub import step_number

COPIED = ("datasets.yaml", "prompts.yaml", "decoding.yaml", "compute.yaml", "verify.yaml",
          "metrics.yaml", "checks.yaml")  # fmt: skip
SMOKE_LINEAGE = "cpu_smoke"
HEADER = "# Written by `python -m homog.jobs smoke` (D-068); CPU smoke copy, do not edit.\n"


def _load(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _dump(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + yaml.safe_dump(data, sort_keys=False, width=100), encoding="utf-8")


def smoke_stage(entry: dict[str, Any], lineage: str, model: dict[str, Any]) -> dict[str, Any]:
    out = {
        "stage": entry["stage"],
        "kind": entry["kind"],
        "model_id": model["model_id"],
        "revision": model["revision"],
        "prompt_format": entry.get("prompt_format", "chat"),
        "label": f"smoke-{lineage}-{entry['stage']}",
    }
    for key in ("assistant_prefill", "rl_step", "display_name"):
        if entry.get(key) not in (None, ""):
            out[key] = entry[key]
    return out


def smoke_registry(models: dict[str, Any], checkpoints: set[tuple[str, str]]) -> dict[str, Any]:
    """Every stage, and every RL checkpoint the experiments name, as the tiny model."""
    tiny = models["lineages"][SMOKE_LINEAGE]["stages"][0]
    lineages: dict[str, Any] = {}
    for name, lin in models["lineages"].items():
        if name == SMOKE_LINEAGE:
            lineages[name] = lin
            continue
        stages = [smoke_stage(s, name, tiny) for s in lin["stages"]]
        for ln, branch in sorted(checkpoints):
            if ln != name:
                continue
            series = lin["rl_checkpoints"][0]
            entry = {"stage": branch, "kind": series["kind"], "rl_step": step_number(branch),
                     "prompt_format": series.get("prompt_format", "chat")}  # fmt: skip
            stages.append(smoke_stage(entry, name, tiny))
        lineages[name] = {"description": f"smoke copy of {name}",
                          "required": lin.get("required", True), "stages": stages,
                          "chain": lin.get("chain", [])}  # fmt: skip
    return {"lineages": lineages}


# Task keys the smoke copy drops: the output budget (one small budget for everything) and the
# seeded subsets. `--limit N` keeps the first N prompts of a run's list, and a subset's first N
# are not the full task's first N, so with subsets the copy jobs (D-063) would find nothing to
# copy. Without them every run starts at the same prompts, as the real subsets sit inside the
# full task that main.yaml runs (checked by reuse_sources).
SMOKE_DROPPED_TASK_KEYS = ("max_new_tokens", "n_prompts", "subset_seed")


def smoke_experiment(exp: dict[str, Any], max_new_tokens: int) -> dict[str, Any]:
    out = {k: v for k, v in exp.items() if k not in ("vllm", "output_root")}
    out["backend"] = "transformers"
    out["transformers"] = {"device": "cpu", "dtype": "float32"}
    out["max_new_tokens"] = max_new_tokens
    out["tasks"] = [  # a task's own budget (D-056, D-072) gives way to the smoke's
        {k: v for k, v in t.items() if k not in SMOKE_DROPPED_TASK_KEYS} for t in exp["tasks"]
    ]
    models = []
    for m in exp["models"]:
        m = dict(m)
        if m.get("max_new_tokens"):  # a model's own budgets (D-070): kept, twice the smoke's
            m["max_new_tokens"] = {t: 2 * max_new_tokens for t in m["max_new_tokens"]}
        if "checkpoint" in m:
            m["stage"] = m.pop("checkpoint")
            m.pop("series_model_id", None)
        models.append(m)
    out["models"] = models
    return out


def write_smoke_configs(plan_path: Path, out_dir: Path, max_new_tokens: int = 48) -> Path:
    """Write the smoke copy of the plan and its configs; returns the copied plan's path."""
    config_dir = plan_path.resolve().parent
    plan = _load(plan_path)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    exp_files: dict[str, Path] = {}
    for g in plan["groups"]:
        exp_files.setdefault(g["experiment"], (config_dir / g["experiment"]).resolve())
    # reuse sources must be copied too
    pending = list(exp_files.values())
    while pending:
        path = pending.pop()
        for r in _load(path).get("reuse", []):
            src = (path.parent / r["experiment"]).resolve()
            key = src.relative_to(config_dir).as_posix()
            if key not in exp_files:
                exp_files[key] = src
                pending.append(src)
    checkpoints: set[tuple[str, str]] = set()
    for rel, path in exp_files.items():
        exp = _load(path)
        checkpoints |= {(m["lineage"], m["checkpoint"]) for m in exp["models"] if "checkpoint" in m}
        _dump(out_dir / rel, smoke_experiment(exp, max_new_tokens))
    for name in COPIED:
        if (config_dir / name).exists():
            shutil.copy(config_dir / name, out_dir / name)
    _dump(out_dir / "models.yaml", smoke_registry(_load(config_dir / "models.yaml"), checkpoints))
    _dump(out_dir / plan_path.name, plan)
    return out_dir / plan_path.name
