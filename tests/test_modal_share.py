"""The Modal share (D-075): prices, admission under the cap, the ledger, and the job runner in
its container. Offline: no Modal SDK, the stage CLI replaced by small subprocesses."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from homog.analysis.platforms import modal_section
from homog.generate.usage import load_compute_rates
from homog.jobs.queue import Job
from homog.modal_share.admission import Projection, decide, lost_for_good
from homog.modal_share.job import JobSpec, run_modal_job
from homog.modal_share.ledger import (
    LAUNCH_FILE,
    JobLedger,
    LedgerSummary,
    admitted_path,
    call_path,
    modal_dir,
    read_ledger,
    rejected_path,
    write_once,
)
from homog.modal_share.settings import load_modal_settings

REPO = Path(__file__).resolve().parents[1]
SETTINGS = load_modal_settings(REPO / "configs" / "modal.yaml")
NOW = datetime(2026, 12, 21, 12, tzinfo=UTC)


def _job(i: int, group: str = "g") -> Job:
    return Job(id=f"core/generate/l/s{i}", kind="generate", experiment="configs/experiments/"
               "main.yaml", model="tulu3_8b/sft", resource="gpu", large_model=True,
               platform="modal", group=group)  # fmt: skip


def _proj(job: Job, hi: float, lo: float = 1.0, left: int = 100) -> Projection:
    return Projection(job.id, left, {g: (0.1, 1.0) for g in SETTINGS.gpu},
                      {g: (lo, hi) for g in SETTINGS.gpu}, ())  # fmt: skip


def test_prices_and_gpu_names():
    assert SETTINGS.gpu == ("H100", "A100-80GB")
    assert SETTINGS.gpu_type("NVIDIA H100 80GB HBM3") == "H100"
    assert SETTINGS.gpu_type("NVIDIA A100-SXM4-80GB") == "A100-80GB"
    assert SETTINGS.gpu_type("NVIDIA L4") is None
    c = SETTINGS.gpu_container
    per_s = 0.001192 + c.cpu * 0.0000131 + c.memory_gib * 0.00000222
    assert SETTINGS.gpu_job_rate_per_s("H100") == pytest.approx(per_s)
    # memory billed at the larger of the reservation and the peak
    assert SETTINGS.gpu_job_rate_per_s("H100", 2 * c.memory_gib) > per_s
    rates = SETTINGS.projection_rates(load_compute_rates(REPO / "configs" / "compute.yaml"))
    assert [g.name for g in rates.gpus][:2] == ["H100", "A100-80GB"]
    assert rates.gpus[0].units_per_hour == pytest.approx(per_s * 3600)
    assert "A100 40GB" in {g.name for g in rates.gpus}  # the prior's GPU, to scale from


def test_admission_keeps_every_allowance_under_the_cap_and_waits_in_order():
    jobs = [_job(i) for i in range(5)]
    proj = {j.id: _proj(j, hi) for j, hi in zip(jobs, [20, 20, 30, 5, 5], strict=True)}
    cands = [(j, False) for j in jobs]
    empty = LedgerSummary({}, None, NOW)
    d = decide(cands, proj, empty, SETTINGS)
    f = SETTINGS.allowance_factor
    budget = SETTINGS.spend_cap_usd - SETTINGS.reserve_usd
    admitted = [x for x in d if x.action == "admit"]
    assert sum(x.allowance_usd or 0 for x in admitted) <= budget
    # 20*1.5 + 20*1.5 = 60 fit in 97; 30*1.5 = 45 does not: it waits, and so does everything
    # after it (plan order), although the 5s would fit
    assert [x.action for x in d] == ["admit", "admit", "wait", "wait", "wait"]
    assert admitted[0].allowance_usd == pytest.approx(20 * f)
    # with nothing running, a job that cannot fit is rejected and the next ones are tried
    spent = {"x": JobLedger("x", calls=[{"status": "done", "cost_usd": 80.0, "started": "1"}])}
    d = decide(cands, proj, LedgerSummary(spent, None, NOW), SETTINGS)
    # $17 free: the three large ones cannot fit (rejected), both $7.50 allowances do
    assert [x.action for x in d] == ["reject", "reject", "reject", "admit", "admit"]
    assert "spend cap" in d[0].reason


def test_if_under_cap_groups_wait_for_the_first_wave():
    a, b = _job(0, "tulu_core_native"), _job(1, "tulu_deployed")
    proj = {a.id: _proj(a, 5), b.id: _proj(b, 5)}
    d = decide([(a, False), (b, True)], proj, LedgerSummary({}, None, NOW), SETTINGS)
    assert [x.action for x in d] == ["admit", "wait"]
    done = {
        a.id: JobLedger(
            a.id,
            admitted={"allowance_usd": 7.5},
            calls=[{"status": "done", "cost_usd": 3.0, "started": "1"}],
        )
    }
    d = decide([(a, False), (b, True)], proj, LedgerSummary(done, None, NOW), SETTINGS)
    assert [x.action for x in d] == ["skip", "admit"]


def test_a_rejection_in_the_same_pass_opens_the_waiting_groups():
    # 2026-12-21: the last first-wave job finished, the admission rejected the sweep (too large
    # for what was left) and left Tulu deployed waiting, with no job left to run it again
    a, sweep, b = _job(0, "tulu_core_native"), _job(1, "sweep"), _job(2, "tulu_deployed")
    proj = {a.id: _proj(a, 5), sweep.id: _proj(sweep, 30), b.id: _proj(b, 5)}
    done = {
        a.id: JobLedger(
            a.id,
            admitted={"allowance_usd": 7.5},
            calls=[{"status": "done", "cost_usd": 70.0, "started": "1"}],
        )
    }
    cands = [(a, False), (sweep, False), (b, True)]
    d = decide(cands, proj, LedgerSummary(done, None, NOW), SETTINGS)
    # $27 free: the sweep's $45 allowance cannot fit with nothing running; Tulu deployed's can
    assert [x.action for x in d] == ["skip", "reject", "admit"]
    # a first-wave job still running keeps the sweep (blocked) and the waiting groups waiting
    r = _job(3, "rl")
    proj[r.id] = _proj(r, 5)
    beat = NOW.isoformat()
    calls = [{"status": "running", "cost_usd": 1.0, "started": "1", "heartbeat": beat}]
    led = {**done, r.id: JobLedger(r.id, admitted={"allowance_usd": 10.0}, calls=calls)}
    cands = [(a, False), (r, False), (sweep, False), (b, True)]
    d = decide(cands, proj, LedgerSummary(led, None, NOW), SETTINGS)
    assert [x.action for x in d] == ["skip", "skip", "wait", "wait"]


def _write_call(root: Path, job_id: str, status: str, beat: datetime, cost: float) -> None:
    p = call_path(root, job_id, beat.strftime("%Y%m%dT%H%M%S"))
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "job_id": job_id,
        "status": status,
        "cost_usd": cost,
        "gpu_s": 60.0,
        "started": beat.isoformat(),
        "heartbeat": beat.isoformat(),
    }
    p.write_text(json.dumps(rec))


def test_ledger_states_spend_and_commitments(tmp_path):
    write_once(admitted_path(tmp_path, "a"), {"job_id": "a", "allowance_usd": 10.0})
    write_once(admitted_path(tmp_path, "b"), {"job_id": "b", "allowance_usd": 10.0})
    write_once(admitted_path(tmp_path, "c"), {"job_id": "c", "allowance_usd": 10.0})
    write_once(admitted_path(tmp_path, "d"), {"job_id": "d", "allowance_usd": 10.0})
    assert not write_once(admitted_path(tmp_path, "a"), {"job_id": "a"})  # written once
    _write_call(tmp_path, "a", "done", NOW - timedelta(minutes=5), 4.0)
    _write_call(tmp_path, "b", "running", NOW - timedelta(minutes=2), 3.0)
    _write_call(tmp_path, "c", "running", NOW - timedelta(hours=2), 2.0)
    write_once(rejected_path(tmp_path, "e"), {"job_id": "e", "reason": "spend cap"})
    led = read_ledger(tmp_path, NOW)
    states = {j: led.jobs[j].state(NOW) for j in "abcde"}
    assert states == {"a": "done", "b": "running", "c": "lost", "d": "queued", "e": "moved"}
    assert led.spent_usd == pytest.approx(9.0)
    assert led.committed_usd == pytest.approx(7.0 + 8.0 + 10.0)  # b, c, d: allowance less spent
    assert lost_for_good(led) == ["c"]


def test_status_warns_36_hours_after_launch_and_on_failures(tmp_path):
    led = LedgerSummary({"core/generate/l/s0": JobLedger("core/generate/l/s0",
                         admitted={"allowance_usd": 5.0},
                         calls=[{"status": "failed", "cost_usd": 1.0, "gpu_s": 10,
                                 "started": "1", "heartbeat": NOW.isoformat()}])},
                        {"time": (NOW - timedelta(hours=40)).isoformat()}, NOW)  # fmt: skip
    rates = load_compute_rates(REPO / "configs" / "compute.yaml")
    from homog.jobs.plan import plan_jobs

    jobs = [j for j in plan_jobs(REPO / "configs" / "queue.yaml", REPO)
            if j.id == "core/generate/tulu3_8b/sft@native"]  # fmt: skip
    led.jobs[jobs[0].id] = led.jobs.pop("core/generate/l/s0")
    led.jobs[jobs[0].id].job_id = jobs[0].id
    lines, warn = modal_section(jobs, led, SETTINGS, tmp_path, REPO, rates, [], "test")
    text = "\n".join(warn)
    assert "unfinished 40 h after its launch" in text and "move --all-modal" in text
    assert "1 jobs lost or failed" in text
    assert any("spent $1.00" in line for line in lines)


FAKE = "import sys, time; time.sleep(float(sys.argv[1])); sys.exit(int(sys.argv[2]))"


def _popen(sleep: float, codes: list[int]):
    import subprocess

    def popen(cmd, **kw):
        code = codes.pop(0) if codes else 0
        return subprocess.Popen([sys.executable, "-c", FAKE, str(sleep), str(code)], **kw)

    return popen


def _spec(tmp_path: Path, allowance: float = 5.0, hand_over: bool = True) -> JobSpec:
    from homog.jobs.plan import plan_jobs

    job = next(j for j in plan_jobs(REPO / "configs" / "queue.yaml", REPO)
               if j.id == "core/generate/tulu3_8b/sft@native")  # fmt: skip
    return JobSpec(job, "", (1.0, 2.0), allowance, hand_over)


def test_job_runner_meters_and_finishes(tmp_path):
    commits: list[int] = []
    rec = run_modal_job(_spec(tmp_path), tmp_path, REPO, SETTINGS, "NVIDIA H100 80GB HBM3",
                        lambda: commits.append(1), heartbeat_s=0.05, poll_s=0.01,
                        popen=_popen(0.2, [0]), check=lambda j, r, repo: [])  # fmt: skip
    assert rec["status"] == "done" and rec["gpu_type"] == "H100"
    rate = SETTINGS.gpu_job_rate_per_s("H100", rec["peak_memory_gib"])
    assert rec["gpu_s"] > 0 and rec["cost_usd"] == pytest.approx(rec["gpu_s"] * rate, abs=1e-4)
    assert commits and not rejected_path(tmp_path, rec["job_id"]).exists()
    led = read_ledger(tmp_path)
    assert led.jobs[rec["job_id"]].state(led.now) == "done"


def test_job_runner_retries_then_hands_over_to_colab(tmp_path):
    rec = run_modal_job(_spec(tmp_path), tmp_path, REPO, SETTINGS, "NVIDIA A100-SXM4-80GB",
                        lambda: None, heartbeat_s=0.05, poll_s=0.01, popen=_popen(0.05, [1, 1]),
                        check=lambda j, r, repo: [])  # fmt: skip
    assert rec["status"] == "failed" and len(rec["attempts"]) == SETTINGS.max_attempts
    moved = json.loads(rejected_path(tmp_path, rec["job_id"]).read_text())
    assert moved["to"] == "colab" and "failed on Modal" in moved["reason"]
    # exit 0 with gaps is incomplete, never done
    rec = run_modal_job(_spec(tmp_path, hand_over=False), tmp_path / "t", REPO, SETTINGS,
                        "NVIDIA H100 80GB HBM3", lambda: None, heartbeat_s=0.05, poll_s=0.01,
                        popen=_popen(0.05, [0, 0]), check=lambda j, r, repo: ["gap"])  # fmt: skip
    assert rec["status"] == "incomplete"
    assert not rejected_path(tmp_path / "t", rec["job_id"]).exists()  # the test hands nothing over


def test_job_runner_stops_past_its_allowance(tmp_path):
    rec = run_modal_job(_spec(tmp_path, allowance=1e-6), tmp_path, REPO, SETTINGS,
                        "NVIDIA H100 80GB HBM3", lambda: None, heartbeat_s=0.05, poll_s=0.01,
                        popen=_popen(30, [0]), check=lambda j, r, repo: [])  # fmt: skip
    assert rec["status"] == "stopped_allowance" and rec["gpu_s"] < 25
    assert rejected_path(tmp_path, rec["job_id"]).exists()


def test_unpriced_gpu_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="not priced"):
        run_modal_job(_spec(tmp_path), tmp_path, REPO, SETTINGS, "NVIDIA L4", lambda: None)


def test_launch_file_is_written_once(tmp_path):
    p = modal_dir(tmp_path) / LAUNCH_FILE
    assert write_once(p, {"time": "a"}) and not write_once(p, {"time": "b"})
    assert json.loads(p.read_text())["time"] == "a"


def test_wall_clock_simulation_follows_the_admission_rule():
    from homog.modal_share.admission import simulate

    def proj(job: Job, hours: float, usd: float) -> Projection:
        return Projection(job.id, 10, {g: (hours, hours) for g in SETTINGS.gpu},
                          {g: (usd, usd) for g in SETTINGS.gpu}, ())  # fmt: skip

    a, b, c, d = _job(0), _job(1), _job(2), _job(3, "tulu_deployed")
    p = {a.id: proj(a, 2, 10), b.id: proj(b, 1, 10), c.id: proj(c, 3, 40), d.id: proj(d, 1, 5)}
    cands = [(a, False), (b, False), (c, False), (d, True)]
    hours, rejected = simulate(cands, p, LedgerSummary({}, None, NOW), SETTINGS, high=True)
    # a, b and c run at once ($15 + $15 + $60 of $97); d waits for the first wave, then runs
    assert hours == pytest.approx(4.0) and rejected == []
    e = _job(4)
    p[e.id] = proj(e, 1, 50)  # a $75 allowance: never fits next to c's, nor after the spend
    hours, rejected = simulate([*cands[:3], (e, False), cands[3]], p,
                               LedgerSummary({}, None, NOW), SETTINGS, high=True)  # fmt: skip
    assert rejected == [e.id] and hours == pytest.approx(4.0)
