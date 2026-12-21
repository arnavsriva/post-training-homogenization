"""Throughput and compute-unit logging to <output_root>/usage.jsonl (D-039).

The GPU is identified with `nvidia-smi`, not torch: initialising CUDA in the process that later
starts vLLM would hold GPU memory that vLLM's gpu_memory_utilization expects to be free.
Compute-unit rates per GPU come from configs/compute.yaml. The estimate covers model loading
and generation only; Colab bills the whole session (setup, idle time), so the true cost is
higher.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from homog.platform import detect_platform

USAGE_FILE = "usage.jsonl"
# A job may log to its own file instead (a path relative to the output root, D-073): Modal runs
# one container per checkpoint in parallel, and appends from several containers to one file on
# a Modal Volume would lose lines. Status reads usage.jsonl and every usage/**/*.jsonl.
USAGE_FILE_ENV = "HOMOG_USAGE_FILE"
USAGE_DIR = "usage"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GpuRate(_Strict):
    pattern: str  # regex, matched case-insensitively against the GPU name
    units_per_hour: float
    # Spec-sheet figures, used only to project a GPU the pilot did not run on (D-057).
    name: str | None = None
    bf16_dense_tflops: float | None = None
    memory_bandwidth_gbs: float | None = None
    spec_source: str | None = None
    # GPU memory (GB): a job whose model needs more (min_gpu_memory_gb, D-070) is projected on
    # the smallest GPU that has enough.
    memory_gb: float | None = None

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        re.compile(v)
        return v


class TaskPrior(_Strict):
    tokens_per_s: float
    mean_tokens: tuple[float, float]  # (low, high) output tokens per sample at a 4096 window


class ThroughputPrior(_Strict):
    """What scripts/status.py projects with until usage.jsonl holds GPU shards of the plan's
    own runs (D-067): the pilot's measurements."""

    source: str
    gpu: str  # a `name` in `gpus`
    load_overhead_min: float
    tasks: dict[str, TaskPrior]


class ComputeRates(_Strict):
    source: str
    gpus: tuple[GpuRate, ...]
    budget_units: float | None = None  # the monthly allowance status.py compares against
    prior: ThroughputPrior | None = None

    def units_per_hour(self, gpu_name: str | None) -> float | None:
        """Rate of the first pattern that matches; None for an unknown GPU or no GPU."""
        if not gpu_name:
            return None
        rate = self.match(gpu_name)
        return rate.units_per_hour if rate else None

    def match(self, gpu_name: str | None) -> GpuRate | None:
        """The first entry whose pattern matches the GPU name."""
        if not gpu_name:
            return None
        for rate in self.gpus:
            if re.search(rate.pattern, gpu_name, re.IGNORECASE):
                return rate
        return None


def load_compute_rates(path: Path) -> ComputeRates:
    with path.open(encoding="utf-8") as fh:
        return ComputeRates.model_validate(yaml.safe_load(fh))


@dataclass(frozen=True)
class DeviceInfo:
    gpu_name: str | None  # None: no NVIDIA GPU visible
    gpu_memory_mib: int | None
    hostname: str


def detect_device() -> DeviceInfo:
    """First GPU's name and memory from nvidia-smi, if present."""
    host = os.uname().nodename
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return DeviceInfo(None, None, host)
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return DeviceInfo(None, None, host)
    first = out.strip().splitlines()[0] if out.strip() else ""
    name, _, mem = first.partition(",")
    return DeviceInfo(name.strip() or None, int(mem) if mem.strip().isdigit() else None, host)


def estimate_units(wall_s: float, units_per_hour: float | None) -> float | None:
    return None if units_per_hour is None else wall_s / 3600.0 * units_per_hour


class UsageLog:
    """Appends one JSON line per event; a reader skips a torn last line after a crash."""

    def __init__(self, path: Path, device: DeviceInfo, rates: ComputeRates | None) -> None:
        self.path = path
        self.device = device
        self.units_per_hour = rates.units_per_hour(device.gpu_name) if rates else None
        self.platform = detect_platform()

    def log(self, event: str, wall_s: float, **fields: Any) -> dict[str, Any]:
        row = {
            "event": event,
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "wall_s": wall_s,
            "gpu_name": self.device.gpu_name,
            "gpu_memory_mib": self.device.gpu_memory_mib,
            "hostname": self.device.hostname,
            "platform": self.platform,
            "units_per_hour": self.units_per_hour,
            "est_units": estimate_units(wall_s, self.units_per_hour),
            **fields,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return row


def usage_path(root: Path) -> Path:
    """This process's usage log: $HOMOG_USAGE_FILE (relative to the root), else usage.jsonl."""
    own = os.environ.get(USAGE_FILE_ENV)
    return root / own if own else root / USAGE_FILE


def read_all_usage(root: Path) -> list[dict[str, Any]]:
    """usage.jsonl plus every usage/**/*.jsonl (Modal's per-job logs, synced to Drive). On the
    Volume, Colab's usage.jsonl arrives again under a new name (usage.v<sha8>.jsonl) each time
    it grew, since nothing there is overwritten (D-076); a row in several copies counts once."""
    rows = read_usage(root / USAGE_FILE)
    for path in sorted(root.glob("usage.v*.jsonl")):  # later copies of it, on the Volume
        rows += read_usage(path)
    for path in sorted((root / USAGE_DIR).rglob("*.jsonl")) if (root / USAGE_DIR).is_dir() else []:
        rows += read_usage(path)
    seen: set[str] = set()
    out = []
    for row in rows:
        key = json.dumps(row, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def read_usage(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # torn line from a killed session
        if isinstance(row, Mapping):
            rows.append(dict(row))
    return rows
