"""Which Modal jobs may run under the spend cap (D-075).

Each job's cost is projected the way scripts/status.py projects Colab units (homog.analysis.
budget), priced in dollars on Modal's GPUs: GPU plus the container's CPU and memory. A job is
admitted with an allowance of `allowance_factor` x its high projection on the first-choice GPU
(H100); its container stops itself past the allowance and hands the rest to Colab. A job is
admitted only if

    spent + committed + its allowance <= spend_cap - reserve

where committed is what admitted jobs may still spend, so the cap holds even if every job runs
to its allowance. Jobs are admitted in plan order (configs/queue.yaml). The first that does not
fit waits, and so does every job after it, while admitted jobs are still running: they release
what they did not spend when they finish, and each finished job runs the admission again. Only
a job that does not fit with nothing else running is rejected; the jobs after it are tried. A
group with `if_under_cap` waits until every earlier Modal job has finished, then is admitted on
the same rule with what was measured meanwhile. A rejected job goes to the Colab queue
(modal/rejected/, applied by the sync) and never comes back to Modal.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from homog.analysis.budget import _Cache, job_cost, measure
from homog.generate.config import ExperimentConfig
from homog.generate.runner import Services, default_services
from homog.generate.usage import ComputeRates
from homog.jobs.plan import load_plan
from homog.jobs.queue import Job
from homog.modal_share.ledger import LedgerSummary
from homog.modal_share.settings import ModalSettings

ACTIVE = ("queued", "running", "lost")
LOST_FINAL_S = 3600.0  # a lost job this long is handed to Colab


@dataclass(frozen=True)
class Projection:
    job_id: str
    samples_left: int
    hours: dict[str, tuple[float, float]]  # Modal GPU -> (low, high) GPU hours
    usd: dict[str, tuple[float, float]]  # Modal GPU -> (low, high) dollars
    basis: tuple[str, ...]

    def usd_range(self) -> tuple[float, float]:
        """Over the fallback list: the cheapest low, the dearest high."""
        return min(lo for lo, _ in self.usd.values()), max(hi for _, hi in self.usd.values())

    def hours_range(self) -> tuple[float, float]:
        return min(lo for lo, _ in self.hours.values()), max(hi for _, hi in self.hours.values())


def modal_jobs(plan_path: Path, jobs: Sequence[Job]) -> list[tuple[Job, bool]]:
    """The plan's Modal GPU jobs in plan order, each with whether its group waits for the rest
    (if_under_cap)."""
    waits = {g.name: g.if_under_cap for g in load_plan(plan_path).groups}
    return [(j, waits.get(j.group or "", False)) for j in jobs
            if j.resource == "gpu" and j.platform == "modal"]  # fmt: skip


def project(
    jobs: Sequence[Job],
    root: Path,
    repo: Path,
    settings: ModalSettings,
    compute: ComputeRates,
    usage: Sequence[dict[str, Any]],
    make_services: Callable[[ExperimentConfig], Services] = default_services,
) -> dict[str, Projection]:
    """Dollars and GPU hours left per job, on each GPU of the fallback list."""
    rates = settings.projection_rates(compute)
    cache = _Cache(repo, make_services)
    runs = {cache.get(j.experiment)[0].name for j in jobs}
    m = measure(usage, rates, runs)
    out: dict[str, Projection] = {}
    for job in jobs:
        c = job_cost(job, cache, root, m, rates)
        hours = {g: c.hours[c.moved.get(g, g)] for g in settings.gpu}
        usd = {g: c.units(g, rates) for g in settings.gpu}
        out[job.id] = Projection(job.id, c.samples_left, hours, usd, tuple(sorted(c.basis)))
    return out


@dataclass(frozen=True)
class Decision:
    job_id: str
    action: str  # admit, reject, wait, skip
    reason: str
    usd: tuple[float, float] | None = None
    allowance_usd: float | None = None


def decide(
    candidates: Sequence[tuple[Job, bool]],
    projections: dict[str, Projection],
    ledger: LedgerSummary,
    settings: ModalSettings,
) -> list[Decision]:
    """Admission decisions in plan order (see the module docstring).

    The first wave is decided before the `if_under_cap` groups, so a first-wave job rejected in
    this pass counts as finished: the waiting groups are admitted in the same pass. (Deciding
    them together left them waiting with no job left to run the admission again: 2026-12-21.)
    """
    available = ledger.available_usd(settings)
    states = {j.id: (ledger.jobs[j.id].state(ledger.now) if j.id in ledger.jobs
                     else "unadmitted") for j, _ in candidates}  # fmt: skip
    active = any(s in ACTIVE for s in states.values())
    first_choice = settings.gpu[0]
    blocked: str | None = None

    def one(job: Job, waits: bool, wave_open: bool) -> Decision:
        nonlocal available, active, blocked
        state = states[job.id]
        if state != "unadmitted":
            return Decision(job.id, "skip", state)
        p = projections.get(job.id)
        if p is None:
            return Decision(job.id, "reject", "no projection")
        usd = p.usd[first_choice]
        if p.samples_left == 0:
            return Decision(job.id, "skip", "nothing left to generate", usd)
        if waits and wave_open:
            return Decision(job.id, "wait", "waits until the earlier Modal jobs finish", usd)
        if math.isnan(usd[1]):
            return Decision(job.id, "reject", "no throughput known to project it", usd)
        allowance = settings.allowance_factor * usd[1]
        if blocked is not None:
            return Decision(job.id, "wait", f"queued behind {blocked}", usd, allowance)
        if allowance <= available:
            available -= allowance
            active = True
            return Decision(job.id, "admit", f"${available:.2f} left after it", usd, allowance)
        if active:
            blocked = job.id
            return Decision(job.id, "wait", f"needs ${allowance:.2f}, ${available:.2f} free "
                            "until running jobs finish", usd, allowance)  # fmt: skip
        return Decision(
            job.id, "reject",
            f"spend cap: its allowance ${allowance:.2f} exceeds the ${available:.2f} left "
            f"under the ${settings.spend_cap_usd:g} cap", usd, allowance,
        )  # fmt: skip

    decided = {job.id: one(job, False, False) for job, waits in candidates if not waits}
    wave_open = any(states[j.id] in ACTIVE or decided[j.id].action in ("admit", "wait")
                    for j, waits in candidates if not waits)  # fmt: skip
    for job, waits in candidates:
        if waits:
            decided[job.id] = one(job, True, wave_open)
    return [decided[job.id] for job, _ in candidates]


@dataclass
class _Running:
    end_h: float
    release_usd: float  # what it hands back when it ends: allowance less what it spent
    waits: bool


def simulate(
    candidates: Sequence[tuple[Job, bool]],
    projections: dict[str, Projection],
    ledger: LedgerSummary,
    settings: ModalSettings,
    high: bool,
) -> tuple[float, list[str]]:
    """Wall-clock hours until the jobs left are done, if each runs on the first-choice GPU for
    its low or high projection, under decide()'s rule: plan order, allowances under the cap,
    head-of-line waiting, and a finished job handing back what it did not spend. Jobs already
    running start at once. Container start and model download are not counted.
    Returns (hours, the ids that would be rejected to Colab)."""
    g = settings.gpu[0]
    available = ledger.available_usd(settings)
    now = ledger.now
    running: list[_Running] = []
    pending: list[tuple[Job, bool]] = []
    for job, waits in candidates:
        p = projections.get(job.id)
        state = ledger.jobs[job.id].state(now) if job.id in ledger.jobs else "unadmitted"
        if p is None or p.samples_left == 0 or state in ("done", "moved", "failed"):
            continue
        cost = p.usd[g][1 if high else 0]
        if state in ACTIVE:  # admitted: its commitment is already out of `available`
            held = ledger.jobs[job.id].committed_usd(now)
            running.append(_Running(p.hours[g][1 if high else 0], max(0.0, held - cost), waits))
        else:
            pending.append((job, waits))
    t, rejected = 0.0, []
    while pending or running:
        wave_open = any(not w for _, w in pending) or any(not r.waits for r in running)
        still: list[tuple[Job, bool]] = []
        blocked = False
        for job, waits in pending:
            p = projections[job.id]
            allowance = settings.allowance_factor * p.usd[g][1]
            if (waits and wave_open) or blocked:
                still.append((job, waits))
            elif math.isnan(allowance):
                rejected.append(job.id)
            elif allowance <= available:
                available -= allowance
                cost = p.usd[g][1 if high else 0]
                hours = p.hours[g][1 if high else 0]
                running.append(_Running(t + hours, allowance - cost, waits))
            elif running:
                blocked = True
                still.append((job, waits))
            else:
                rejected.append(job.id)
        pending = still
        if not running:
            if pending and wave_open:
                continue  # the first wave is over: the waiting groups come next
            rejected += [j.id for j, _ in pending]
            break
        running.sort(key=lambda r: r.end_h)
        first = running.pop(0)
        t, available = first.end_h, available + first.release_usd
    return t, rejected


def lost_for_good(ledger: LedgerSummary, after_s: float = LOST_FINAL_S) -> list[str]:
    """Jobs whose container stopped beating this long ago without finishing (a lost job keeps
    its allowance committed until then)."""
    out = []
    for jid, j in ledger.jobs.items():
        if j.state(ledger.now) == "lost":
            beat = j.calls[-1].get("heartbeat")
            if beat and (ledger.now - datetime.fromisoformat(beat)).total_seconds() > after_s:
                out.append(jid)
    return sorted(out)


def decision_lines(decisions: Sequence[Decision], projections: dict[str, Projection]) -> list[str]:
    lines = [f"{'job':58s} {'action':7s} {'H100 hours':>11s} {'H100 $':>13s}  why"]
    for d in decisions:
        p = projections.get(d.job_id)
        h = next(iter(p.hours.values())) if p else (float("nan"), float("nan"))
        usd = f"{d.usd[0]:6.2f}-{d.usd[1]:<6.2f}" if d.usd else " " * 13
        lines.append(f"{d.job_id:58s} {d.action:7s} {h[0]:5.2f}-{h[1]:<5.2f} {usd}  {d.reason}")
    return lines
