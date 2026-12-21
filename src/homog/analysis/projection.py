"""Project the compute units of an experiment from a pilot's measurements (D-057).

For each model x format x task x decoder of the target experiment:

    hours = samples x mean output tokens per sample / tokens per second, plus one model load
    per model; units = hours x the GPU's rate (configs/compute.yaml).

- Tokens per second come from the pilot's shards on each GPU, per task. For a GPU the pilot did
  not run on, the measured rate is scaled by the spec-sheet ratio of dense bf16 throughput and
  of memory bandwidth; the two ratios bound the range. This is not a measurement.
- Output lengths come from the pilot's samples of the same checkpoint, or else from the range
  over the pilot's checkpoints. Each sample is capped at the target's budget
  (max_model_len - its input length, and the task's max_new_tokens). A pilot sample cut at
  the pilot's cap is open-ended: the low estimate keeps it at the cap, the high estimate lets
  it run to the target's budget.
- Load overhead per model is the pilot's mean of (process wall - generation wall). It covers
  the download, vLLM start-up, encoding and the cache purge.
- Verification and metrics: the pilot's wall time per verified sample and per metric prompt,
  scaled to the target. These are rough, because their cost differs by task.

Known biases. Throughput was measured at the pilot's caps; with longer outputs each shard's
tail of long samples lowers it, and this is not modeled. Deployed decoding (T 0.6) is assumed
to be as long as native. Base and Tulu checkpoints are assumed to be as long as the pilot's
Olmo checkpoints, and Tulu (Llama 3.1 8B) to be as fast.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from homog.generate.config import ExperimentConfig
from homog.generate.plan import TaskData, context_length, resolve_model, task_max_new_tokens
from homog.generate.usage import ComputeRates, GpuRate
from homog.models.registry import ModelRegistry

CODE_MATH = ("code", "math")


def gpu_family(rates: ComputeRates, gpu_name: str | None) -> str | None:
    rate = rates.match(gpu_name)
    return (rate.name or rate.pattern) if rate else gpu_name


def projected_gpus(rates: ComputeRates) -> list[GpuRate]:
    return [g for g in rates.gpus if g.name and g.bf16_dense_tflops and g.memory_bandwidth_gbs]


@dataclass(frozen=True)
class Measured:
    """What a pilot measured, as the projection needs it."""

    rates: dict[tuple[str, str], float]  # (GPU family, task) -> output tokens per second
    overhead_s: float | None  # mean per model load
    verify_s_per_sample: float | None
    metrics_s_per_prompt: float | None
    cpu_where: str  # where the CPU stages were measured


def measure(usage: Sequence[Mapping[str, Any]], run: str, rates: ComputeRates) -> Measured:
    tokens: dict[tuple[str, str], float] = defaultdict(float)
    wall: dict[tuple[str, str], float] = defaultdict(float)
    for u in usage:
        if u.get("run") != run:
            continue
        if u.get("event") == "shard" and u.get("wall_s") and not u.get("reused_from"):
            key = (gpu_family(rates, u.get("gpu_name")) or "CPU", u["task"])
            tokens[key] += u.get("output_tokens") or 0
            wall[key] += u["wall_s"]
    models = [u for u in usage if u.get("run") == run and u.get("event") == "model"
              and u.get("status") == "ok" and u.get("generate_s") is not None]  # fmt: skip
    overhead = [m["wall_s"] - m["generate_s"] for m in models if m.get("n_new_shards")]
    ver = [u for u in usage if u.get("run") == run and u.get("event") == "verify"]
    met = [u for u in usage if u.get("run") == run and u.get("event") == "metrics"]
    n_ver = sum(u.get("verdicts") or 0 for u in ver)
    n_met = sum(u.get("prompts") or 0 for u in met)
    where = sorted({str(u.get("gpu_name") or "CPU") for u in [*ver, *met]})
    return Measured(
        rates={k: tokens[k] / wall[k] for k in tokens if wall[k] > 0},
        overhead_s=float(np.mean(overhead)) if overhead else None,
        verify_s_per_sample=sum(u["wall_s"] for u in ver) / n_ver if n_ver else None,
        metrics_s_per_prompt=sum(u["wall_s"] for u in met) / n_met if n_met else None,
        cpu_where=", ".join(where) or "not measured",
    )


def rate_range(
    measured: Measured, rates: ComputeRates, gpu: GpuRate, task: str
) -> tuple[float, float, str] | None:
    """(low, high, how) tokens/s of `task` on `gpu`: measured, or scaled from a measured GPU."""
    assert gpu.name is not None
    own = measured.rates.get((gpu.name, task))
    if own is not None:
        return own, own, "measured"
    for other in projected_gpus(rates):
        r = measured.rates.get((other.name or "", task))
        if r is None or other is gpu:
            continue
        assert other.bf16_dense_tflops and other.memory_bandwidth_gbs
        assert gpu.bf16_dense_tflops and gpu.memory_bandwidth_gbs
        ratios = (gpu.bf16_dense_tflops / other.bf16_dense_tflops,
                  gpu.memory_bandwidth_gbs / other.memory_bandwidth_gbs)  # fmt: skip
        return (
            r * min(ratios),
            r * max(ratios),
            f"{other.name} x {min(ratios):.2f}-{max(ratios):.2f}",
        )
    return None


def length_range(
    samples: pd.DataFrame, max_model_len: int, budget: int | None
) -> tuple[float, float]:
    """Mean output tokens per sample under the target's budget: (low, high)."""
    cap = (max_model_len - samples.n_input_tokens.to_numpy()).clip(min=1)
    if budget:
        cap = np.minimum(cap, budget)
    n = samples.n_tokens.to_numpy()
    low = np.minimum(n, cap)
    high = np.where(samples.hit_cap.to_numpy() & (cap > n), cap, low)
    return float(low.mean()), float(high.mean())


@dataclass
class Projection:
    experiment: str
    cells: pd.DataFrame  # one row per model x format x task x decoder
    per_model: pd.DataFrame
    totals: pd.DataFrame  # one row per projected GPU
    cpu: dict[str, float | None]
    notes: list[str] = field(default_factory=list)


def project(
    config: ExperimentConfig,
    models: ModelRegistry,
    tasks: Mapping[tuple[str, str], TaskData],
    domains: Mapping[str, str],
    pilot_samples: pd.DataFrame,
    measured: Measured,
    rates: ComputeRates,
) -> Projection:
    gpus = projected_gpus(rates)
    notes: list[str] = []
    rows = []
    for ref in config.models:
        spec = resolve_model(ref, models)
        own = pilot_samples[(pilot_samples.model_id == spec.model_id)
                            & (pilot_samples.revision == spec.revision)]  # fmt: skip
        for fmt in spec.formats:
            for (task, _split), td in tasks.items():
                n = len(td.prompts) * config.k
                budget = task_max_new_tokens(config, td, spec)
                ctx = context_length(config, spec)
                src = own[(own.task == task) & (own.format == fmt)]
                if len(src):
                    lo, hi = length_range(src, ctx, budget)
                    basis = "same checkpoint"
                else:
                    ranges = [
                        length_range(g, ctx, budget)
                        for _, g in pilot_samples[pilot_samples.task == task].groupby(
                            ["model_id", "revision"]
                        )
                    ]
                    if not ranges:
                        notes.append(f"{task}: not in the pilot; not projected")
                        continue
                    lo, hi = min(r[0] for r in ranges), max(r[1] for r in ranges)
                    basis = f"range over {len(ranges)} pilot checkpoints"
                for dec in config.decoders_for(ref):
                    row: dict[str, Any] = {
                        "model": f"{ref.lineage}/{ref.stage or ref.checkpoint}",
                        "format": fmt,
                        "task": task,
                        "decoder": dec,
                        "samples": n,
                        "tokens_lo": n * lo,
                        "tokens_hi": n * hi,
                        "length_basis": basis,
                        "domain": domains.get(task, ""),
                    }
                    for g in gpus:
                        rr = rate_range(measured, rates, g, task)
                        if rr is None:
                            row[f"{g.name} h_lo"] = row[f"{g.name} h_hi"] = np.nan
                            continue
                        r_lo, r_hi, how = rr
                        row[f"{g.name} h_lo"] = n * lo / r_hi / 3600.0
                        row[f"{g.name} h_hi"] = n * hi / r_lo / 3600.0
                        row[f"{g.name} rate"] = how
                    rows.append(row)
    cells = pd.DataFrame(rows)
    overhead_h = (measured.overhead_s or 0.0) / 3600.0
    if measured.overhead_s is None:
        notes.append("no model load measured in the pilot: load overhead counted as 0")
    sums = ["samples", "tokens_lo", "tokens_hi",
            *[c for c in cells.columns if c.endswith((" h_lo", " h_hi"))]]  # fmt: skip
    per_model = (
        cells.groupby(["model", "decoder"], sort=False)[sums]
        .sum(min_count=1)  # an unprojected GPU stays NaN
        .reset_index()
    )
    loads = len(config.models)
    totals = []
    for g in gpus:
        h_lo = cells[f"{g.name} h_lo"].sum(min_count=1) + loads * overhead_h
        h_hi = cells[f"{g.name} h_hi"].sum(min_count=1) + loads * overhead_h
        totals.append(
            {
                "gpu": g.name,
                "units_per_hour": g.units_per_hour,
                "hours_lo": h_lo,
                "hours_hi": h_hi,
                "units_lo": h_lo * g.units_per_hour,
                "units_hi": h_hi * g.units_per_hour,
                "rate_basis": ", ".join(
                    sorted(set(cells.get(f"{g.name} rate", pd.Series()).dropna()))
                ),
            }
        )
    verify_samples = int(cells.loc[cells.domain.isin(CODE_MATH), "samples"].sum())
    metric_prompts = int((cells.samples / config.k).sum())
    cpu = {
        "verify_samples": verify_samples,
        "verify_hours": verify_samples * measured.verify_s_per_sample / 3600.0
        if measured.verify_s_per_sample
        else None,
        "metric_prompts": metric_prompts,
        "metrics_hours": metric_prompts * measured.metrics_s_per_prompt / 3600.0
        if measured.metrics_s_per_prompt
        else None,
    }
    return Projection(config.name, cells, per_model, pd.DataFrame(totals), cpu, notes)


def format_projection(p: Projection, budget: float, measured: Measured) -> str:
    lines = [f"== Projection: {p.experiment} =="]
    n = int(p.cells.samples.sum()) if len(p.cells) else 0
    lo, hi = p.cells.tokens_lo.sum(), p.cells.tokens_hi.sum()
    lines.append(f"{n:,} samples; {lo / 1e6:.1f}-{hi / 1e6:.1f} M output tokens "
                 f"(low: pilot lengths; high: samples cut at the pilot's cap run to the full "
                 f"budget)")  # fmt: skip
    oh = measured.overhead_s
    lines.append(f"load overhead per model: {oh / 60:.1f} min (pilot mean)" if oh else
                 "load overhead per model: not measured (counted as 0)")  # fmt: skip
    pm = p.per_model.copy()
    pm["Mtok"] = [
        f"{a / 1e6:.1f}-{b / 1e6:.1f}" for a, b in zip(pm.tokens_lo, pm.tokens_hi, strict=True)
    ]
    for g in p.totals.itertuples():
        if pm[f"{g.gpu} h_lo"].isna().all():
            continue
        pm[f"{g.gpu} units"] = [
            f"{a * g.units_per_hour:.1f}-{b * g.units_per_hour:.1f}"
            for a, b in zip(pm[f"{g.gpu} h_lo"], pm[f"{g.gpu} h_hi"], strict=True)
        ]
    show = ["model", "decoder", "samples", "Mtok", *[c for c in pm.columns if c.endswith(" units")]]
    lines.append("per model x decoder, generation only (add the load overhead once per model):")
    lines.append(pm[show].to_string(index=False))
    lines.append("totals, generation + loads:")
    if not measured.rates or p.totals[["hours_lo", "hours_hi"]].isna().all().all():
        seen = sorted({gpu for gpu, _ in measured.rates}) or ["nothing"]
        lines.append(f"  no L4 or A100 throughput in the pilot (measured on: {', '.join(seen)}): "
                     "units not projected")  # fmt: skip
    for g in p.totals.itertuples():
        if not (np.isfinite(g.hours_lo) and np.isfinite(g.hours_hi)):
            continue
        share = f"{g.units_lo / budget:.0%}-{g.units_hi / budget:.0%} of {budget:g}"
        lines.append(f"  {g.gpu}: {g.hours_lo:.1f}-{g.hours_hi:.1f} h = {g.units_lo:.1f}-"
                     f"{g.units_hi:.1f} units ({share}); rates: {g.rate_basis}")  # fmt: skip
    c = p.cpu
    vh = "n/a" if c["verify_hours"] is None else f"{c['verify_hours']:.1f} h"
    mh = "n/a" if c["metrics_hours"] is None else f"{c['metrics_hours']:.1f} h"
    lines.append(
        f"CPU stages (rough, measured on {measured.cpu_where}): verify "
        f"{c['verify_samples']:,} samples ~{vh}; metrics {c['metric_prompts']:,} prompt cells "
        f"~{mh}. In the GPU session they cost that runtime's rate; a CPU runtime's rate is not "
        f"in compute.yaml."
    )
    lines += [f"note: {x}" for x in p.notes]
    return "\n".join(lines)
