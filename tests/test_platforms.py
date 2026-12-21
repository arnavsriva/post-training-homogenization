"""Two platforms (D-072 to D-074): platform detection, exclusive job claims across concurrent
workers, done only once outputs are complete, Colab's GPU preference and Modal jobs moved to
Colab. Offline: the stage subprocesses are replaced by fake executors."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

from homog.generate.usage import read_all_usage
from homog.jobs import claims
from homog.jobs.gpu import GpuInfo
from homog.jobs.queue import Job, JobQueue, MoveEntry, QueueState, TodoEntry
from homog.jobs.runner import RunnerOptions, gpu_preference, run_queue, select_jobs
from homog.platform import detect_platform

REPO = Path(__file__).resolve().parents[1]
PILOT = "configs/experiments/pilot.yaml"
L4 = GpuInfo("NVIDIA L4", 23034, 8.9)
A100 = GpuInfo("NVIDIA A100-SXM4-40GB", 40960, 8.0)


def _job(i: int, kind: str = "verify", resource: str = "cpu", **kw) -> Job:
    return Job(id=f"t/{kind}/m/{i:02d}", kind=kind, experiment=PILOT,  # type: ignore[arg-type]
               model="olmo3_7b_instruct/sft", resource=resource, decoders=(f"d{i:02d}",),
               **kw)  # fmt: skip


def test_platform_detection():
    assert detect_platform({}) == "local"
    assert detect_platform({"MODAL_TASK_ID": "ta-1"}) == "modal"
    assert detect_platform({"COLAB_RELEASE_TAG": "x"}) == "colab"
    assert detect_platform({"HOMOG_PLATFORM": "modal", "COLAB_RELEASE_TAG": "x"}) == "modal"


WORKER = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from homog.jobs.queue import JobQueue
    from homog.jobs.runner import RunnerOptions, run_queue

    qdir, log, session, repo = sys.argv[1:5]

    def fake(cmd, cwd, env, log_path):
        job = cmd[cmd.index("--decoding") + 1]
        with open(log, "a") as fh:
            fh.write(f"{job} {session}\\n")
        time.sleep(0.15)
        return 0, ["ok"]

    opts = RunnerOptions(resource="cpu", repo_root=Path(repo), output_root=Path(qdir).parent,
                         host="me", session=session, poll_s=0.05, wait_s=0.0, heartbeat_s=0.2)
    run_queue(JobQueue(Path(qdir)), opts, None, execute=fake, check_outputs=lambda j: [],
              say=lambda s: None)
""")


def test_two_concurrent_cpu_workers_never_run_a_job_twice(tmp_path):
    qdir = tmp_path / "queue"
    q = JobQueue(qdir)
    q.seed([_job(i) for i in range(12)])
    log = tmp_path / "runs.log"
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    procs = [subprocess.Popen([sys.executable, str(script), str(qdir), str(log), f"w{n}",
                               str(REPO)]) for n in (1, 2)]  # fmt: skip
    for p in procs:
        assert p.wait(timeout=120) == 0
    runs = log.read_text().split("\n")[:-1]
    jobs = [r.split()[0] for r in runs]
    assert sorted(jobs) == [f"d{i:02d}" for i in range(12)]  # each job exactly once
    assert {r.split()[1] for r in runs} == {"w1", "w2"}  # both workers took jobs
    state = q.load()
    assert not state.todo and len(state.done) == 12
    for i in range(12):  # every claim released, history kept
        c = claims.current_claim(qdir, f"t/verify/m/{i:02d}")
        assert c is not None and c.released


def test_a_stale_claim_is_taken_over_and_a_live_one_is_not(tmp_path):
    a = claims.try_claim(tmp_path, "j", "s1", "vm1", "NVIDIA L4")
    assert a is not None
    assert claims.try_claim(tmp_path, "j", "s2", "vm2", None) is None  # live elsewhere
    assert claims.try_claim(tmp_path, "j", "s2", "vm2", None, stale_s=-1) is not None  # stale


def test_exit_zero_with_incomplete_outputs_is_not_done(tmp_path):
    q = JobQueue(tmp_path / "queue")
    q.seed([_job(0)])
    opts = RunnerOptions(resource="cpu", repo_root=REPO, output_root=tmp_path, host="me",
                         poll_s=0.01, wait_s=0.0)  # fmt: skip
    out = run_queue(q, opts, None, execute=lambda *a: (0, ["ok"]),
                    check_outputs=lambda j: ["core/x/humanevalplus/native: shard 0003 missing"],
                    say=lambda s: None)  # fmt: skip
    assert out.done == [] and len(out.retried) + len(out.failed) >= 1
    state = q.load()
    err = state.failed[0].error if state.failed else state.todo[0].last_error
    assert err is not None and err.exit_code == 0
    assert "outputs are incomplete" in err.message and "shard 0003" in err.message


def _state(entries: list[TodoEntry]) -> QueueState:
    return QueueState(todo=entries)


def test_gpu_preference_a100_takes_a100_only_then_largest_l4_smallest():
    def e(i, group, size, a100=False, moved=None):
        return TodoEntry(**_job(i, "generate", "gpu", group=group, est_tokens=size,
                                min_gpu_memory_gb=32 if a100 else None,
                                moved=moved, large_model=True).model_dump())  # fmt: skip

    jobs = [e(0, "g1", 10), e(1, "g1", 30), e(2, "g1", 20, a100=True), e(3, "g2", 99),
            e(4, "g0", 5, moved="cap")]  # fmt: skip
    state = _state(jobs)
    big = [j.id[-2:] for j in gpu_preference(jobs, state, A100)]
    assert big == ["02", "01", "00", "03", "04"]  # group order; A100-only, then largest; moved last
    small = [j.id[-2:] for j in gpu_preference([j for j in jobs if j.id[-2:] != "02"], state, L4)]
    assert small == ["00", "01", "03", "04"]  # smallest first within the group


def test_moves_put_modal_jobs_on_colab_and_runners_take_only_their_platform(tmp_path):
    q = JobQueue(tmp_path / "queue")
    jobs = [_job(0, "generate", "gpu", platform="modal", large_model=True),
            _job(1, "generate", "gpu", platform="colab", large_model=True)]  # fmt: skip
    q.seed(jobs)
    opts = RunnerOptions(resource="gpu", repo_root=REPO, output_root=tmp_path, host="me")
    sel = select_jobs(q.load(), opts, q.dir, {}, L4)
    assert [e.id for e in sel.runnable] == [jobs[1].id]
    assert [e.id for e, _ in sel.elsewhere] == [jobs[0].id]
    q.add_moves([MoveEntry(job_id=jobs[0].id, reason="spend cap", time="2026-12-21T00:00:00")])
    state = q.load()
    moved = next(e for e in state.todo if e.id == jobs[0].id)
    assert moved.platform == "colab" and moved.moved == "spend cap"
    sel = select_jobs(state, opts, q.dir, {}, L4)
    assert [e.id for e in sel.runnable] == [jobs[1].id, jobs[0].id]  # moved jobs last
    assert q.add_moves([MoveEntry(job_id=jobs[0].id, reason="again", time="x")]) == []


def test_usage_rows_in_several_copies_count_once(tmp_path):
    row = {"event": "shard", "time": "t1", "wall_s": 1.0}
    (tmp_path / "usage.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "usage.v0123abcd.jsonl").write_text(
        json.dumps(row) + "\n" + json.dumps({**row, "time": "t2"}) + "\n"
    )
    (tmp_path / "usage" / "modal").mkdir(parents=True)
    (tmp_path / "usage" / "modal" / "j.jsonl").write_text(json.dumps({**row, "time": "t3"}) + "\n")
    assert sorted(r["time"] for r in read_all_usage(tmp_path)) == ["t1", "t2", "t3"]
