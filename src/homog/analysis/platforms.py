"""Status of both platforms (D-072, D-075): jobs done, pending and pending-copy per platform;
Colab units used and projected; Modal dollars spent and projected; projected GPU hours; and the
finish date at the current pace. Loud warnings: Colab over its units, Modal past the cap, the
Modal share unfinished 36 hours after launch, Modal jobs lost or handed over after failing.

The Modal ledger is read from <output_root>/modal/ (Drive's copy, current as of the last
`sync_results.py --modal-to-drive`), or from the Volume itself with --modal-live.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from homog.analysis.budget import WARN_BAR, report
from homog.generate.usage import ComputeRates
from homog.jobs.queue import Job, QueueState
from homog.modal_share.admission import modal_jobs, project, simulate
from homog.modal_share.ledger import LedgerSummary
from homog.modal_share.settings import ModalSettings

PACE_WINDOW_DAYS = 7.0


def platform_of(row: Mapping[str, Any]) -> str:
    """A usage row's platform; rows from before D-073 are Colab's."""
    return str(row.get("platform") or "colab")


def gpu_hours(rows: Sequence[Mapping[str, Any]]) -> float:
    """GPU wall hours of model runs (load and generation) in usage rows."""
    return sum(float(r.get("wall_s") or 0.0) for r in rows
               if r.get("event") == "model" and r.get("gpu_name")) / 3600  # fmt: skip


def pace_per_day(rows: Sequence[Mapping[str, Any]], now: datetime) -> float | None:
    """GPU hours per calendar day over the last week (or since the first GPU run)."""
    runs = [r for r in rows if r.get("event") == "model" and r.get("gpu_name") and r.get("time")]
    if not runs:
        return None
    start = now - timedelta(days=PACE_WINDOW_DAYS)
    first = min(datetime.fromisoformat(r["time"]) for r in runs)
    span = (now - max(first, start)).total_seconds() / 86400
    recent = [r for r in runs if datetime.fromisoformat(r["time"]) >= start]
    return gpu_hours(recent) / max(span, 1 / 24)


def finish(remaining_h: float, per_day: float | None, now: datetime) -> str:
    if remaining_h <= 0:
        return "nothing left"
    if not per_day:
        return "no pace yet"
    return (now + timedelta(days=remaining_h / per_day)).strftime("%Y-%m-%d")


@dataclass
class JobCounts:
    done: int = 0
    todo: int = 0
    failed: int = 0
    moved: int = 0

    def text(self) -> str:
        return (f"{self.done} done, {self.todo} pending, {self.failed} failed"
                + (f", {self.moved} moved from Modal" if self.moved else ""))  # fmt: skip


def job_lines(state: QueueState, jobs: Sequence[Job]) -> tuple[list[str], list[str]]:
    """Per-platform job counts, and the pending-copy jobs with the Colab job each waits on."""
    done, failed = state.done_ids(), state.failed_ids()
    todo = {e.id: e for e in state.todo}
    counts = {"colab GPU": JobCounts(), "modal GPU": JobCounts(), "CPU (Drive side)": JobCounts()}
    pending: list[str] = []
    for j in jobs:
        e = todo.get(j.id)
        if j.resource == "cpu":
            key = "CPU (Drive side)"
        elif e is not None and e.moved:
            key = "colab GPU"
            counts[key].moved += 1
        else:
            key = f"{j.platform} GPU"
        c = counts.setdefault(key, JobCounts())
        if j.id in done:
            c.done += 1
        elif j.id in failed:
            c.failed += 1
        else:
            c.todo += 1
        if j.kind == "generate" and j.reuse_only and j.id not in done:
            waiting = [a for a in j.after if a not in done]
            if waiting:
                pending.append(f"  pending-copy {j.id}: waiting on Colab ({', '.join(waiting)})")
            else:
                pending.append(f"  pending-copy {j.id}: runnable (the sync or the CPU runner)")
    lines = [f"{k:17s} {c.text()}" for k, c in counts.items()]
    return lines, pending


def colab_section(
    plan_path: Path,
    jobs: Sequence[Job],
    state: QueueState,
    stops: Sequence[Any],
    usage: Sequence[Mapping[str, Any]],
    root: Path,
    repo: Path,
    rates: ComputeRates,
    budget: float,
    used_override: float | None,
    ref_gpu: str | None,
    now: datetime,
) -> tuple[list[str], bool]:
    """The budget report over the jobs Colab runs (its own, those moved from Modal, the CPU
    jobs), with units counted from Colab's rows only."""
    todo = {e.id: e for e in state.todo}

    def on_colab(j: Job) -> bool:
        return j.resource == "gpu" and (
            j.platform == "colab" or (j.id in todo and todo[j.id].platform == "colab")
        )

    groups = {j.group for j in jobs if on_colab(j)}
    # the groups with Colab GPU work (their CPU jobs too); the other groups' CPU jobs are
    # counted in the jobs table and cost no GPU units
    mine = [j for j in jobs if on_colab(j) or (j.resource == "cpu" and j.group in groups)]
    colab_rows = [r for r in usage if platform_of(r) == "colab"]
    rep = report(plan_path, mine, state, stops, usage, root, repo, rates, budget, used_override,
                 ref_gpu, used_usage=colab_rows, title="Colab Pro+ (units)")  # fmt: skip
    lines = list(rep.lines)
    pace = pace_per_day(colab_rows, now)
    logged = gpu_hours(colab_rows)
    lines.append(f"GPU hours logged on Colab: {logged:.1f}; pace "
                 + (f"{pace:.1f} GPU-h/day (last {PACE_WINDOW_DAYS:g} days)" if pace
                    else "none yet"))  # fmt: skip
    for gpu, (lo, hi) in rep.hours.items():
        when = (f"finish at this pace {finish(lo, pace, now)} to {finish(hi, pace, now)}"
                if pace else "a finish date once Colab has logged a day's pace")  # fmt: skip
        lines.append(f"projected GPU hours left on {gpu}: {lo:.1f}-{hi:.1f}; {when}")
    return lines, rep.over_budget


def modal_section(
    jobs: Sequence[Job],
    ledger: LedgerSummary,
    settings: ModalSettings,
    root: Path,
    repo: Path,
    rates: ComputeRates,
    usage: Sequence[Mapping[str, Any]],
    source: str,
    plan_path: Path | None = None,
) -> tuple[list[str], list[str]]:
    """(lines, warnings) for the Modal share."""
    now = ledger.now
    mjobs = [j for j in jobs if j.resource == "gpu" and j.platform == "modal"]
    states = {j.id: (ledger.jobs[j.id].state(now) if j.id in ledger.jobs else "unadmitted")
              for j in mjobs}  # fmt: skip
    by: dict[str, list[str]] = {}
    for jid, s in states.items():
        by.setdefault(s, []).append(jid)
    beats = [
        c.get("heartbeat") for j in ledger.jobs.values() for c in j.calls if c.get("heartbeat")
    ]
    lines = [f"== Modal (dollars, cap ${settings.spend_cap_usd:g}): ledger from {source}"
             + (f", newest heartbeat {max(beats)}" if beats else "") + " ==",
             f"spent ${ledger.spent_usd:.2f} (metered: GPU, CPU and memory seconds at the "
             f"configs/modal.yaml prices; `modal billing report` has the billed figure); "
             f"committed ${ledger.committed_usd:.2f}; free ${ledger.available_usd(settings):.2f} "
             f"after the ${settings.reserve_usd:g} reserve",
             "jobs: " + ", ".join(f"{len(v)} {k}" for k, v in sorted(by.items()))]  # fmt: skip
    left = [j for j in mjobs if states[j.id] not in ("done", "moved")]
    lo = hi = h_lo = h_hi = 0.0
    proj = {}
    if left:
        proj = project(left, root, repo, settings, rates, usage)
        g = settings.gpu[0]
        for p in proj.values():
            lo += p.usd[g][0]
            hi += p.usd[g][1]
            h_lo += p.hours[g][0]
            h_hi += p.hours[g][1]
    launched = ledger.launched_at()
    gpu_h = sum(j.gpu_s for j in ledger.jobs.values()) / 3600
    pace = None
    if launched is not None:
        elapsed_d = max((now - launched).total_seconds() / 86400, 1 / 24)
        pace = gpu_h / elapsed_d
    lines.append(f"GPU hours used on Modal: {gpu_h:.1f}"
                 + (f" since the launch at {launched:%Y-%m-%d %H:%M} UTC ({pace:.1f} GPU-h/day)"
                    if launched and pace else " (not launched)"))  # fmt: skip
    lines.append(f"projected for the {len(left)} jobs left: ${lo:.2f}-{hi:.2f}, "
                 f"{h_lo:.1f}-{h_hi:.1f} {settings.gpu[0]} GPU hours")  # fmt: skip
    if left and plan_path is not None:
        cands = modal_jobs(plan_path, left)
        w_lo, _ = simulate(cands, proj, ledger, settings, high=False)
        w_hi, r_hi = simulate(cands, proj, ledger, settings, high=True)
        start = "from now" if launched else "if launched now"
        lines.append(
            f"wall-clock {start}, containers in parallel under the admission rule: "
            f"{w_lo:.1f}-{w_hi:.1f} h, finishing {now + timedelta(hours=w_lo):%Y-%m-%d %H:%M} "
            f"to {now + timedelta(hours=w_hi):%Y-%m-%d %H:%M} UTC (without container start and "
            "model downloads)"
            + (f"; {len(r_hi)} jobs would go to Colab at the high projection" if r_hi else "")
        )
    warn: list[str] = []
    if ledger.spent_usd + hi > settings.spend_cap_usd and left:
        warn.append(f"!!! Modal: spent ${ledger.spent_usd:.2f} + projected ${hi:.2f} may pass the "
                    f"${settings.spend_cap_usd:g} cap; the admission holds the rest back or "
                    "hands it to Colab (D-075)")  # fmt: skip
    bad = sorted(by.get("lost", []) + by.get("failed", []))
    failed_moves = []
    for jid in by.get("moved", []):
        if "spend cap" not in str((ledger.jobs[jid].rejected or {}).get("reason")):
            failed_moves.append(jid)
    if bad or failed_moves:
        warn.append(f"!!! Modal: {len(bad)} jobs lost or failed, {len(failed_moves)} handed to "
                    "Colab after errors: " + ", ".join((bad + failed_moves)[:6]))  # fmt: skip
        warn.append("!!! The Colab queue may start early (D-072). Read their logs under "
                    "modal/logs/ on the Volume or Drive.")  # fmt: skip
    if launched is not None and left:
        hours = (now - launched).total_seconds() / 3600
        if hours > settings.fallback_after_h:
            warn += [f"!!! Modal: the share is unfinished {hours:.0f} h after its launch (more "
                     f"than {settings.fallback_after_h:g} h): {len(left)} jobs left.",
                     "!!! You may start Colab now. To hand Colab the Modal jobs not yet done:",
                     "!!!   modal app stop homog",
                     "!!!   python -m homog.jobs move --all-modal --reason fallback"]  # fmt: skip
    return lines, warn


def warning_block(warn: Sequence[str]) -> list[str]:
    return ["", WARN_BAR, *warn, WARN_BAR] if warn else []


def utc_now() -> datetime:
    return datetime.now(UTC)
