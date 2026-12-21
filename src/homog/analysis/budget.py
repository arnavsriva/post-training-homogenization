"""Budget status of a queue plan (D-067): jobs done and pending, compute units used so far,
projected units for what is left, and a loud warning when the projection exceeds the budget.

Units used are the logged estimate in <output_root>/usage.jsonl: model loads, generated shards
and any verification or metrics run on a GPU, at the rates of configs/compute.yaml. Colab bills
whole sessions (setup, idle time, sessions killed before they logged), so this is a lower
bound; `--used` replaces it with the figure Colab shows.

Projection, per generate job not done, per task x decoder cell:
    GPU hours = samples left x tokens per sample / tokens per second, plus one model load.
- Samples left: the cell's planned samples minus those in complete shards.
- Tokens per sample: measured for the same checkpoint, format, task and decoder in the plan's
  runs; else the same checkpoint and task under another decoder; else the range of
  configs/compute.yaml's prior (the pilot) widened by every checkpoint measured on the task.
  A reasoning format (raw_chat, reasoning_chat) not yet measured for the checkpoint runs from
  that range's high end to the cell's cap, its token budget (D-070): the pilot measured no
  reasoning traces.
- Tokens per second: pooled over every GPU shard in usage.jsonl for the task, else the prior;
  a GPU not measured is scaled from a measured one by the spec-sheet ratios (D-057). Unmeasured
  reasoning cells take the slowest task's rate as their low end (long outputs are KV-bound on
  Olmo, Q-007).
- A job that needs more GPU memory than a GPU has (min_gpu_memory_gb, D-070) is priced on the
  smallest projected GPU with enough, in that GPU's column too.
- Copy jobs (reuse-only, D-063) and the CPU stages cost no GPU units.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from homog.analysis.projection import gpu_family, projected_gpus
from homog.generate.cli import default_config_dir
from homog.generate.config import ExperimentConfig, load_experiment
from homog.generate.plan import TaskData, context_length, resolve_model, task_max_new_tokens
from homog.generate.runner import (
    Registries,
    Services,
    default_services,
    load_registries,
    model_dir,
    select_tasks,
)
from homog.generate.shards import MANIFEST
from homog.generate.usage import ComputeRates, GpuRate
from homog.jobs.plan import load_plan
from homog.jobs.queue import Job, QueueState
from homog.models.registry import REASONING_FORMATS

WARN_BAR = "!" * 100


def units_used(usage: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Logged units by GPU: model loads, generated shards, GPU-side verify and metrics."""
    out: dict[str, float] = defaultdict(float)
    for u in usage:
        ev = u.get("event")
        if ev == "shard" and u.get("reused_from"):
            continue
        if ev in ("shard", "model_load", "verify", "metrics") and u.get("est_units"):
            out[str(u.get("gpu_name"))] += float(u["est_units"])
    return dict(out)


@dataclass
class Measured:
    rates: dict[tuple[str, str], float]  # (GPU family, task) -> tokens/s
    lengths: dict[tuple[str, str, str], float]  # (model slug, task, decoder) -> tokens/sample
    overhead_s: float | None


def measure(usage: Sequence[Mapping[str, Any]], rates: ComputeRates, runs: set[str]) -> Measured:
    """Throughput from every generated GPU shard; lengths only from the plan's own runs (their
    budget is the projection's)."""
    tok: dict[tuple[str, str], float] = defaultdict(float)
    wall: dict[tuple[str, str], float] = defaultdict(float)
    ltok: dict[tuple[str, str, str], float] = defaultdict(float)
    lsam: dict[tuple[str, str, str], int] = defaultdict(int)
    overhead = []
    for u in usage:
        if u.get("event") == "shard" and not u.get("reused_from"):
            fam = gpu_family(rates, u.get("gpu_name"))
            if fam and u.get("wall_s"):
                tok[(fam, u["task"])] += u.get("output_tokens") or 0
                wall[(fam, u["task"])] += u["wall_s"]
            if u.get("run") in runs and u.get("n_samples"):
                key = (u["model"], u["task"], u["decoder"])
                ltok[key] += u.get("output_tokens") or 0
                lsam[key] += u["n_samples"]
        if (u.get("event") == "model" and u.get("status") == "ok" and u.get("n_new_shards")
                and u.get("generate_s") is not None and u.get("gpu_name")):  # fmt: skip
            overhead.append(u["wall_s"] - u["generate_s"])
    return Measured(
        rates={k: tok[k] / wall[k] for k in tok if wall[k] > 0},
        lengths={k: ltok[k] / lsam[k] for k in ltok},
        overhead_s=sum(overhead) / len(overhead) if overhead else None,
    )


def task_rate(m: Measured, rates: ComputeRates, gpu: GpuRate, task: str) -> tuple[float, float]:
    """(low, high) tokens/s of `task` on `gpu`; (nan, nan) when nothing is known."""
    own = m.rates.get((gpu.name or "", task))
    if own is not None:
        return own, own
    known = {fam: r for (fam, t), r in m.rates.items() if t == task}
    if not known and rates.prior and task in rates.prior.tasks:
        known = {rates.prior.gpu: rates.prior.tasks[task].tokens_per_s}
    if gpu.name in known:
        return known[gpu.name], known[gpu.name]
    for other in projected_gpus(rates):
        if other.name in known and other is not gpu:
            assert other.bf16_dense_tflops and other.memory_bandwidth_gbs
            assert gpu.bf16_dense_tflops and gpu.memory_bandwidth_gbs
            ratios = (gpu.bf16_dense_tflops / other.bf16_dense_tflops,
                      gpu.memory_bandwidth_gbs / other.memory_bandwidth_gbs)  # fmt: skip
            r = known[other.name]
            return r * min(ratios), r * max(ratios)
    return float("nan"), float("nan")


def tokens_per_sample(
    m: Measured, rates: ComputeRates, slug: str, task: str, decoder: str
) -> tuple[float, float, str]:
    own = m.lengths.get((slug, task, decoder))
    if own is not None:
        return own, own, "measured"
    same = [v for (s, t, _), v in m.lengths.items() if s == slug and t == task]
    if same:
        return min(same), max(same), "same checkpoint, other decoder"
    others = [v for (_, t, _), v in m.lengths.items() if t == task]
    prior = rates.prior.tasks.get(task) if rates.prior else None
    lows = [*others, *([prior.mean_tokens[0]] if prior else [])]
    highs = [*others, *([prior.mean_tokens[1]] if prior else [])]
    if not lows:
        return float("nan"), float("nan"), "unknown"
    return min(lows), max(highs), "prior and other checkpoints"


def slowest_rate(m: Measured, rates: ComputeRates, gpu: GpuRate) -> float:
    """The lowest low-end tokens/s of any task on `gpu` (nan when nothing is known)."""
    tasks = {t for _, t in m.rates} | set(rates.prior.tasks if rates.prior else ())
    lows = [task_rate(m, rates, gpu, t)[0] for t in sorted(tasks)]
    lows = [r for r in lows if r == r]
    return min(lows) if lows else float("nan")


def runs_on(gpu: GpuRate, job: Job, rates: ComputeRates) -> GpuRate | None:
    """The GPU a job is priced on in `gpu`'s column: `gpu` itself, or the smallest projected
    GPU with the memory the job needs (D-070); None if none has enough."""
    need = job.min_gpu_memory_gb
    if need is None or gpu.memory_gb is None or gpu.memory_gb >= need:
        return gpu
    big = [g for g in projected_gpus(rates) if g.memory_gb is not None and g.memory_gb >= need]
    return min(big, key=lambda g: g.memory_gb or 0.0) if big else None


@dataclass
class JobCost:
    job: Job
    samples_left: int
    hours: dict[str, tuple[float, float]] = field(default_factory=dict)  # GPU -> (lo, hi)
    basis: set[str] = field(default_factory=set)
    # GPU column -> the GPU the job is priced on there, when it needs a larger one (D-070)
    moved: dict[str, str] = field(default_factory=dict)

    def units(self, gpu: str, rates: ComputeRates) -> tuple[float, float]:
        on = self.moved.get(gpu, gpu)
        lo, hi = self.hours[on]
        return lo * _rate(rates, on), hi * _rate(rates, on)


def _done_samples(unit_dir: Path) -> int:
    path = unit_dir / MANIFEST
    if not path.exists():
        return 0
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return sum(int(e.get("n_records", 0)) for e in manifest["shards"].values())


class _Cache:
    def __init__(self, repo: Path, make_services: Callable[[ExperimentConfig], Services]) -> None:
        self.repo = repo
        self.make_services = make_services
        self.exp: dict[str, tuple[ExperimentConfig, Registries]] = {}
        self.tasks: dict[str, dict[tuple[str, str], TaskData]] = {}

    def get(self, rel: str) -> tuple[ExperimentConfig, Registries, dict[tuple[str, str], TaskData]]:
        if rel not in self.exp:
            path = self.repo / rel
            config = load_experiment(path)
            regs = load_registries(default_config_dir(path))
            self.exp[rel] = (config, regs)
            self.tasks[rel] = select_tasks(config, regs, self.make_services(config))
        config, regs = self.exp[rel]
        return config, regs, self.tasks[rel]


def job_cost(job: Job, cache: _Cache, root: Path, m: Measured, rates: ComputeRates) -> JobCost:
    config, regs, tasks = cache.get(job.experiment)
    ref = next(r for r in config.models if f"{r.lineage}/{r.stage or r.checkpoint}" == job.model)
    spec = resolve_model(ref, regs.models)
    decs = job.decoders or config.decoders_for(ref)
    cost = JobCost(job, 0, {g.name or "": (0.0, 0.0) for g in projected_gpus(rates)})
    for fmt in spec.formats:
        reasoning = fmt in REASONING_FORMATS
        for td in tasks.values():
            if td.task not in config.tasks_for(ref):
                continue
            cap = task_max_new_tokens(config, td, spec) or context_length(config, spec)
            n_prompts = len(td.prompts) if job.limit is None else min(job.limit, len(td.prompts))
            for d in decs:
                unit = model_dir(root, config, spec, fmt) / td.dir_name / d
                left = max(0, n_prompts * config.k - _done_samples(unit))
                cost.samples_left += left
                if job.reuse_only or not left:
                    continue
                lo_len, hi_len, basis = tokens_per_sample(m, rates, spec.slug_for(fmt), td.task, d)
                unmeasured = reasoning and basis not in (
                    "measured",
                    "same checkpoint, other decoder",
                )
                if unmeasured:
                    lo_len, hi_len = min(hi_len, cap), float(cap)
                    basis = "reasoning format: the prior's high end to the cap"
                cost.basis.add(basis)
                for g in projected_gpus(rates):
                    r_lo, r_hi = task_rate(m, rates, g, td.task)
                    if unmeasured:
                        r_lo = min(r_lo, slowest_rate(m, rates, g))
                    h_lo, h_hi = cost.hours[g.name or ""]
                    cost.hours[g.name or ""] = (h_lo + left * lo_len / r_hi / 3600,
                                                h_hi + left * hi_len / r_lo / 3600)  # fmt: skip
    if cost.samples_left and not job.reuse_only:
        oh = m.overhead_s
        if oh is None and rates.prior:
            oh = rates.prior.load_overhead_min * 60
        for g, (lo, hi) in cost.hours.items():
            cost.hours[g] = (lo + (oh or 0) / 3600, hi + (oh or 0) / 3600)
    for g in projected_gpus(rates):
        on = runs_on(g, job, rates)
        if on is None:
            raise ValueError(f"{job.id} needs a GPU with >= {job.min_gpu_memory_gb:g} GB; "
                             "configs/compute.yaml projects none")  # fmt: skip
        if on is not g:
            cost.moved[g.name or ""] = on.name or ""
    return cost


@dataclass
class BudgetReport:
    lines: list[str]
    over_budget: bool
    # GPU -> (low, high) projected GPU hours for what is left, on the GPU it is priced on
    hours: dict[str, tuple[float, float]] = field(default_factory=dict)


def report(
    plan_path: Path,
    jobs: Sequence[Job],
    state: QueueState,
    stops: Sequence[Any],
    usage: Sequence[Mapping[str, Any]],
    root: Path,
    repo: Path,
    rates: ComputeRates,
    budget: float,
    used_override: float | None = None,
    ref_gpu: str | None = None,
    make_services: Callable[[ExperimentConfig], Services] = default_services,
    used_usage: Sequence[Mapping[str, Any]] | None = None,
    title: str | None = None,
) -> BudgetReport:
    """`ref_gpu`: the GPU the cumulative column and the warning use (default: the prior's,
    the A100 that Q-007 prefers for Olmo). `usage` measures throughput and lengths;
    `used_usage` (default: the same) counts the units used, e.g. only Colab's rows (D-072).
    Plan groups without jobs in `jobs` are left out."""
    plan = load_plan(plan_path)
    done, failed = state.done_ids(), state.failed_ids()
    # A job's --limit is set when it is seeded (e.g. the smoke queue); the queue entry has it.
    queued = {e.id: e.limit for e in (*state.todo, *state.done, *state.failed)}
    jobs = [j.model_copy(update={"limit": queued[j.id]}) if j.id in queued else j for j in jobs]
    cache = _Cache(repo, make_services)
    runs = {cache.get(j.experiment)[0].name for j in jobs}
    m = measure(usage, rates, runs)
    gpus = [g for g in projected_gpus(rates)]
    names = [g.name or "" for g in gpus]
    ref = ref_gpu or (rates.prior.gpu if rates.prior else None) or (names[0] if names else "")
    if names and ref not in names:
        raise ValueError(f"unknown GPU {ref!r}; compute.yaml projects {names}")
    names = sorted(names, key=lambda n: n != ref)  # the reference GPU first
    by_gpu = units_used(usage if used_usage is None else used_usage)
    logged = sum(by_gpu.values())
    used = logged if used_override is None else used_override
    remaining = budget - used
    lines = [f"== {title or 'Budget status'}: {plan_path} ==",
             f"output root {root}; queue: {len(state.todo)} todo, {len(state.done)} done, "
             f"{len(state.failed)} failed"]  # fmt: skip
    for s in stops:
        lines.append(f"!!! STOPPED lineage {s.lineage} by {s.by}: {'; '.join(s.reasons[:1])}")
    head = f"{'group':18s} {'generate':>13s} {'cpu jobs':>13s} {'samples left':>13s}"
    for n in names:
        head += f" {n + ' units':>16s}"
    head += f" {'cum. ' + names[0]:>16s}  fits?" if names else ""
    lines += ["", head]
    cum = [0.0, 0.0]
    total = {n: [0.0, 0.0] for n in names}
    hours = {n: [0.0, 0.0] for n in names}
    out_lo = out_hi = None
    bases: set[str] = set()
    moved: set[str] = set()
    for grp in plan.groups:
        gj = [j for j in jobs if j.group == grp.name]
        if not gj:
            continue
        gen = [j for j in gj if j.kind == "generate"]
        cpu = [j for j in gj if j.kind != "generate"]
        left = [j for j in gen if j.id not in done]
        costs = [job_cost(j, cache, root, m, rates) for j in left if not j.reuse_only]
        for c in costs:
            bases |= c.basis
            for col, on in c.moved.items():
                moved.add(f"{c.job.model} on {on} in the {col} column")
            for n in names:
                lo_h, hi_h = c.hours[c.moved.get(n, n)]
                hours[n][0] += lo_h
                hours[n][1] += hi_h
        row = (f"{grp.name + (' (optional)' if grp.optional else ''):18s} "
               f"{sum(j.id in done for j in gen):>5d}/{len(gen):<3d}done "
               f"{sum(j.id in done for j in cpu):>5d}/{len(cpu):<3d}done "
               f"{sum(c.samples_left for c in costs):>13,d}")  # fmt: skip
        for n in names:
            lo = sum(c.units(n, rates)[0] for c in costs)
            hi = sum(c.units(n, rates)[1] for c in costs)
            total[n][0] += lo
            total[n][1] += hi
            row += f" {lo:7.1f}-{hi:<8.1f}"
        if names:
            first = names[0]
            cum = [total[first][0], total[first][1]]
            fits = "yes" if cum[1] <= remaining else ("maybe" if cum[0] <= remaining else "NO")
            if out_hi is None and cum[1] > remaining:
                out_hi = grp.name
            if out_lo is None and cum[0] > remaining:
                out_lo = grp.name
            row += f" {cum[0]:7.1f}-{cum[1]:<8.1f} {fits}"
        lines.append(row)
        if any(j.id in failed for j in gj):
            lines.append(f"  {sum(j.id in failed for j in gj)} failed jobs in {grp.name}: "
                         "`python -m homog.jobs status` shows the errors")  # fmt: skip
    src = "--used (Colab's figure)" if used_override is not None else "usage.jsonl (lower bound)"
    detail = ", ".join(f"{g}: {u:.2f}" for g, u in sorted(by_gpu.items())) or "nothing logged"
    lines += ["", f"units used: {used:.2f} from {src}; logged {logged:.2f} ({detail})",
              f"budget {budget:g} - used {used:.2f} = {remaining:.2f} units remaining"]  # fmt: skip
    for n in names:
        lo, hi = total[n]
        lines.append(
            f"projected for what is left on {n}: {lo:.1f}-{hi:.1f} units"
            + (" (the reference GPU)" if n == ref else "")
        )
    basis = "measured in usage.jsonl" if m.rates else "the pilot prior in configs/compute.yaml"
    lines.append(f"(throughput: {basis}; lengths: {', '.join(sorted(bases)) or 'n/a'}; GPU only, "
                 "the CPU runtime's stages are not counted)")  # fmt: skip
    if moved:
        lines.append("(needs a larger GPU, priced there: " + "; ".join(sorted(moved)) + ")")
    over = bool(names) and total[names[0]][1] > remaining
    if over:
        first = names[0]
        lo, hi = total[first]
        sure = lo > remaining
        lines += ["", WARN_BAR,
                  f"!!! WARNING: the projection for what is left ({lo:.1f}-{hi:.1f} {first} units) "
                  f"{'EXCEEDS' if sure else 'may exceed'} the {remaining:.1f} units remaining.",
                  f"!!! At the high estimate the budget runs out in group {out_hi}"
                  + (f"; at the low estimate in {out_lo}." if out_lo else
                     "; at the low estimate everything fits."),
                  "!!! The queue runs in plan order, so earlier groups finish first. Cut from the "
                  "end of configs/queue.yaml (DECISIONS D-062).",
                  WARN_BAR]  # fmt: skip
    return BudgetReport(lines, over, {n: (lo, hi) for n, (lo, hi) in hours.items()})


def _rate(rates: ComputeRates, name: str) -> float:
    return next(g.units_per_hour for g in rates.gpus if g.name == name)
