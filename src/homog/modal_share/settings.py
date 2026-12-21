"""configs/modal.yaml as a typed model, and Modal's prices (D-075)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from homog.generate.usage import ComputeRates, GpuRate


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Container(_Strict):
    cpu: float = Field(gt=0)
    memory_gib: float = Field(gt=0)
    timeout_h: float | None = Field(default=None, gt=0, le=24)  # Modal's limit is 24 h


class Prices(_Strict):
    gpu_per_s: dict[str, float]
    cpu_core_per_s: float = Field(ge=0)
    memory_gib_per_s: float = Field(ge=0)


class GpuSpec(_Strict):
    name: str
    pattern: str  # regex against the nvidia-smi name, case-insensitive
    bf16_dense_tflops: float
    memory_bandwidth_gbs: float
    memory_gb: float
    spec_source: str | None = None

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        re.compile(v)
        return v


class TestJob(_Strict):
    job: str  # a generate job id of configs/queue.yaml
    limit: int = Field(gt=0)
    root: str  # its own output root on the Volume, apart from the real layout


class ModalSettings(_Strict):
    app_name: str
    output_volume: str
    model_volume: str
    hf_secret: str
    python_version: str
    gpu: tuple[str, ...]  # first choice, then the fallbacks
    gpu_container: Container
    cpu_container: Container
    prices: Prices
    spend_cap_usd: float = Field(gt=0)
    reserve_usd: float = Field(ge=0)
    allowance_factor: float = Field(ge=1)
    max_attempts: int = Field(ge=1)
    gpus: tuple[GpuSpec, ...]
    fallback_after_h: float = Field(gt=0)
    test: TestJob

    @model_validator(mode="after")
    def _priced(self) -> ModalSettings:
        names = {g.name for g in self.gpus}
        for g in self.gpu:
            if g not in self.prices.gpu_per_s or g not in names:
                raise ValueError(f"GPU {g!r} needs a price (prices.gpu_per_s) and a spec (gpus)")
        if self.gpu_container.timeout_h is None:
            raise ValueError("gpu_container.timeout_h is required")
        return self

    def gpu_type(self, gpu_name: str | None) -> str | None:
        """The priced GPU an nvidia-smi name is (None if it matches none)."""
        if not gpu_name:
            return None
        for g in self.gpus:
            if re.search(g.pattern, gpu_name, re.IGNORECASE):
                return g.name
        return None

    def rate_per_s(self, gpu: str | None, cpu: float, memory_gib: float) -> float:
        """Dollars per second of a container: GPU, plus its CPU cores and memory (Modal bills
        the larger of what is reserved and what is used)."""
        g = self.prices.gpu_per_s[gpu] if gpu else 0.0
        return g + cpu * self.prices.cpu_core_per_s + memory_gib * self.prices.memory_gib_per_s

    def gpu_job_rate_per_s(self, gpu: str, peak_memory_gib: float | None = None) -> float:
        c = self.gpu_container
        mem = max(c.memory_gib, peak_memory_gib or 0.0)
        return self.rate_per_s(gpu, c.cpu, mem)

    def projection_rates(self, compute: ComputeRates) -> ComputeRates:
        """compute.yaml's rates with Modal's GPUs first, priced in dollars per hour of a GPU job
        container, so homog.analysis.budget prices a job in dollars on them. The Colab GPUs stay
        (after them) as the measured or prior throughput the Modal GPUs are scaled from."""
        own = tuple(
            GpuRate(
                pattern=g.pattern,
                units_per_hour=self.gpu_job_rate_per_s(g.name) * 3600,
                name=g.name,
                bf16_dense_tflops=g.bf16_dense_tflops,
                memory_bandwidth_gbs=g.memory_bandwidth_gbs,
                spec_source=g.spec_source,
                memory_gb=g.memory_gb,
            )
            for g in self.gpus
            if g.name in self.gpu
        )
        names = {g.name for g in own}
        rest = tuple(g for g in compute.gpus if g.name and g.name not in names)
        return compute.model_copy(update={"gpus": own + rest})


def load_modal_settings(path: Path) -> ModalSettings:
    with path.open(encoding="utf-8") as fh:
        return ModalSettings.model_validate(yaml.safe_load(fh))
