"""The job queue on Drive and its runner (D-055): seeding, transitions, failures, kill/resume,
leases and the GPU policy. The stage subprocesses are replaced by a fake executor."""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from homog.jobs.cli import main as jobs_main
from homog.jobs.gpu import GpuInfo, large_model_check, parse_gpu_line
from homog.jobs.lease import Lease, hold_lease, lease_path, read_lease
from homog.jobs.plan import experiment_jobs, plan_jobs
from homog.jobs.queue import (
    DONE_FILE,
    FAILED_FILE,
    TODO_FILE,
    DoneEntry,
    Job,
    JobQueue,
    QueueState,
    TodoEntry,
)
from homog.jobs.runner import (
    CHECK_STOP_EXIT,
    RunnerOptions,
    job_command,
    run_logged,
    run_queue,
    select_jobs,
)

REPO = Path(__file__).resolve().parents[1]
L4 = GpuInfo("NVIDIA L4", 23034, 8.9)
PILOT = "configs/experiments/pilot.yaml"


def _jobs() -> list[Job]:
    return experiment_jobs(REPO / PILOT, REPO)


def _opts(tmp_path: Path, resource: str = "gpu", **kw) -> RunnerOptions:
    kw = {"poll_s": 1.0, "wait_s": 0.0, **kw}
    return RunnerOptions(resource=resource, repo_root=REPO, output_root=tmp_path, host="me", **kw)  # type: ignore[arg-type]


class FakeExecutor:
    """Records each job it runs; `codes` maps a job's model and kind to exit codes in turn."""

    def __init__(self, codes: dict[tuple[str, str], list[int]] | None = None, crash: str = ""):
        self.calls: list[tuple[str, str]] = []
        self.codes = codes or {}
        self.crash = crash

    def __call__(self, cmd, cwd, env, log_path):
        kind = {"checks": "check"}.get(cmd[3].split(".")[1], cmd[3].split(".")[1])
        model = cmd[cmd.index("--model") + 1]
        self.calls.append((kind, model))
        assert env["HOMOG_OUTPUT_ROOT"] and Path(cwd) == REPO
        assert read_lease(lease_path(log_path.parents[2], f"pilot/{kind}/{model}")) is not None
        if self.crash == f"{kind}:{model}":
            raise KeyboardInterrupt  # the session dies (or the user stops the cell)
        queue = self.codes.get((kind, model), [0])
        code = queue.pop(0) if len(queue) > 1 else queue[0]
        tail = [f"{kind} {model}", "RuntimeError: CUDA out of memory"] if code else ["ok"]
        return code, tail


def test_experiment_jobs_one_per_stage_and_model():
    jobs = _jobs()
    ids = [j.id for j in jobs]
    assert ids == [
        "pilot/generate/olmo3_7b_instruct/sft",
        "pilot/generate/olmo3_7b_instruct/rlvr",
        "pilot/verify/olmo3_7b_instruct/sft",
        "pilot/check/olmo3_7b_instruct/sft",
        "pilot/verify/olmo3_7b_instruct/rlvr",
        "pilot/check/olmo3_7b_instruct/rlvr",
        "pilot/metrics/olmo3_7b_instruct/sft",
        "pilot/metrics/olmo3_7b_instruct/rlvr",
    ]
    gen, ver, chk, met = jobs[0], jobs[2], jobs[3], jobs[6]
    assert gen.resource == "gpu" and gen.large_model and gen.after == ()
    assert ver.resource == "cpu" and ver.after == (gen.id,)
    assert chk.resource == "cpu" and chk.after == (ver.id,)
    assert met.after == (ver.id,)
    assert {j.experiment for j in jobs} == {PILOT}
    smoke = experiment_jobs(REPO / "configs/experiments/smoke_cpu.yaml", REPO)
    assert smoke[0].resource == "cpu" and not smoke[0].large_model  # transformers on CPU


def test_the_queue_plan_follows_d062_and_d069():
    jobs = plan_jobs(REPO / "configs/queue.yaml", REPO)
    gen = [j for j in jobs if j.kind == "generate"]
    groups = list(dict.fromkeys(j.group for j in gen))
    # D-069: RQ1's chains (Olmo's 5 stages, Tulu), RL-Zero, then the contributions
    assert groups == ["olmo_core_native", "tulu_core_native", "rlzero", "rl_trajectory",
                      "decoding_sweep", "core_deployed", "think"]  # fmt: skip
    olmo = [j.model.split("/")[1] for j in gen if j.group == "olmo_core_native"]
    assert olmo == ["base", "sft_think_warmstart", "sft", "dpo", "rlvr"]
    think = {j.model for j in gen if j.group == "think"}
    assert think == {"olmo3_7b_think/dpo", "olmo3_7b_think/rlvr"}  # Think-SFT is core's
    ids = [j.id for j in jobs]
    assert len(ids) == len(set(ids))
    # contributions right after the Olmo core they copy from; the six branches farthest-first
    traj = [j.model.split("/")[1] for j in gen if j.group == "rl_trajectory" and not j.reuse_only]
    assert traj == ["step_250", "step_150", "step_400", "step_050", "step_300", "step_200"]
    copies = {j.id: j for j in gen if j.reuse_only}
    assert set(copies) == {
        "rl_trajectory/generate/olmo3_7b_instruct/dpo",
        "rl_trajectory/generate/olmo3_7b_instruct/rlvr",
        *(f"decoding_sweep/generate/olmo3_7b_instruct/{m}@native"
          for m in ("base", "sft", "dpo", "rlvr")),
    }  # fmt: skip
    for j in copies.values():
        assert j.resource == "cpu" and not j.large_model
        stage = j.model.split("/")[1]
        assert j.after == (f"core/generate/olmo3_7b_instruct/{stage}@native",)
    sweep = [j for j in gen if j.group == "decoding_sweep" and not j.reuse_only]
    assert {j.decoders for j in sweep} == {("t06", "t08", "t12", "t15_minp01")}
    assert all(j.resource == "gpu" and j.large_model for j in gen if not j.reuse_only)
    a100 = {j.model for j in gen if j.min_gpu_memory_gb}  # long reasoning outputs (D-070)
    assert a100 == {"olmo3_7b_instruct/sft_think_warmstart", "olmo3_7b_think/dpo",
                    "olmo3_7b_think/rlvr"}  # fmt: skip
    # every generated job is checked after its verification; copies are not checked again
    checks = {j.id: j for j in jobs if j.kind == "check"}
    assert len(checks) == len(gen) - len(copies)
    for c in checks.values():
        assert c.after == (c.id.replace("/check/", "/verify/"),)
    # RL-Zero runs native only, on its own domain's tasks
    rz = [j for j in gen if j.group == "rlzero"]
    assert [j.model for j in rz] == ["olmo3_7b_rlzero/rlzero_code", "olmo3_7b_rlzero/rlzero_math"]
    assert not any(j.model.startswith("olmo3_7b_rlzero") for j in gen if j.group == "core_deployed")
    assert all(j.decoders == ("deployed",) for j in gen if j.group == "core_deployed")
    for gone in ("core", "rq3", "rq5", "replication"):  # replaced by D-062
        assert not (REPO / f"configs/experiments/{gone}.yaml").exists()


def test_a_plan_refuses_a_cell_queued_twice(tmp_path):
    (tmp_path / "configs").mkdir()
    plan = tmp_path / "configs" / "queue.yaml"
    exp = (REPO / PILOT).resolve()
    plan.write_text(yaml.safe_dump({"groups": [
        {"name": "a", "experiment": str(exp)},
        {"name": "b", "experiment": str(exp), "models": ["olmo3_7b_instruct/sft"]},
    ]}))  # fmt: skip
    with pytest.raises(ValueError, match="queued twice"):
        plan_jobs(plan, REPO)


def test_seed_ordered_follows_the_plan_and_keeps_attempts(tmp_path):
    q = JobQueue(tmp_path)
    jobs = _jobs()
    q.seed([jobs[1], jobs[0]])  # an older queue in another order
    q.record_failure(jobs[0], _error(), max_attempts=5)
    stray = jobs[0].model_copy(update={"id": "old/generate/x/y", "model": "x/y"})
    q.seed([stray])
    added, outside = q.seed_ordered(jobs)
    state = q.load()
    assert [e.id for e in state.todo] == [*(j.id for j in jobs), stray.id]
    assert state.todo[0].attempts == 1 and outside == [stray.id]
    assert {j.id for j in added} == {j.id for j in jobs[2:]}
    _, outside = q.seed_ordered(jobs, prune=True)
    assert [e.id for e in q.load().todo] == [j.id for j in jobs] and outside == [stray.id]


def _error():
    from homog.jobs.queue import ErrorInfo

    return ErrorInfo(time="t", host="h", exit_code=1, message="boom")


def test_a_failed_check_stops_its_lineage(tmp_path):
    q = JobQueue(tmp_path / "queue")
    q.seed(_jobs())
    stop_tail = [
        "  STOP: humanevalplus/native: pass@1 0.020 vs card 0.698",  # the findings list
        "STOP: olmo3_7b_instruct: humanevalplus/native: pass@1 0.020 vs card 0.698",
        "HELD: olmo3_7b_instruct: its later generation jobs are held. ...",
    ]

    def fake(cmd, cwd, env, log_path):
        kind = cmd[3].split(".")[1]
        if kind == "checks":
            return CHECK_STOP_EXIT, stop_tail
        return 0, ["ok"]

    # the GPU generates the first model; its check fails on the CPU runtime
    run_queue(q, _opts(tmp_path, max_jobs=1), L4, execute=fake, say=lambda s: None)
    cpu = run_queue(q, _opts(tmp_path, "cpu", max_jobs=2), None, execute=fake, say=lambda s: None)
    assert cpu.stopped == ["olmo3_7b_instruct"]
    assert "pilot/check/olmo3_7b_instruct/sft" in q.load().done_ids()
    (stop,) = q.stops()
    assert stop.by == "pilot/check/olmo3_7b_instruct/sft"
    assert stop.reasons == ["humanevalplus/native: pass@1 0.020 vs card 0.698"]
    # the lineage's next generation job is held, with the way out in the reason
    gpu = run_queue(q, _opts(tmp_path), L4, execute=fake, say=lambda s: None)
    assert gpu.done == [] and gpu.stop_reason.endswith("1 held by stopped lineages")
    sel = select_jobs(q.load(), _opts(tmp_path), q.dir, {s.lineage: s for s in q.stops()})
    assert "unstop olmo3_7b_instruct" in sel.blocked[0][1]
    assert q.remove_stop("olmo3_7b_instruct") is not None and q.stops() == []
    assert run_queue(q, _opts(tmp_path), L4, execute=fake, say=lambda s: None).done == [
        "pilot/generate/olmo3_7b_instruct/rlvr"
    ]


def test_smoke_copy_replaces_every_model_and_keeps_the_formats(tmp_path):
    from homog.generate.config import load_experiment
    from homog.jobs.smoke import write_smoke_configs
    from homog.models.registry import load_model_registry

    out = REPO / "outputs" / f"test_smoke_{os.getpid()}"
    try:
        plan = write_smoke_configs(REPO / "configs/queue.yaml", out / "configs", 32)
        reg = load_model_registry(out / "configs/models.yaml")
        real = load_model_registry(REPO / "configs/models.yaml")
        tiny = real.lineages["cpu_smoke"].stages[0]
        for name, lin in reg.lineages.items():
            for st in lin.stages:
                assert (st.model_id, st.revision) == (tiny.model_id, tiny.revision)
                if name != "cpu_smoke":
                    assert st.label == f"smoke-{name}-{st.stage}"
        fmt = {
            (n, s.stage): s.prompt_format for n, lin in real.lineages.items() for s in lin.stages
        }
        for n, lin in reg.lineages.items():
            for s in lin.stages:
                assert fmt.get((n, s.stage), "chat") == s.prompt_format
        traj = load_experiment(out / "configs/experiments/rl_trajectory.yaml")
        assert traj.backend == "transformers" and traj.max_new_tokens == 32
        assert all(m.checkpoint is None for m in traj.models)
        assert traj.reuse[0].experiment == "main.yaml"
        jobs = plan_jobs(plan, REPO, limit=2)
        assert all(j.resource == "cpu" and j.limit == 2 for j in jobs)
        assert len(jobs) == len(plan_jobs(REPO / "configs/queue.yaml", REPO))
    finally:
        import shutil

        shutil.rmtree(out, ignore_errors=True)


def test_seed_is_idempotent_and_files_are_readable(tmp_path):
    q = JobQueue(tmp_path / "queue")
    assert len(q.seed(_jobs())) == 8
    assert q.seed(_jobs()) == []
    rows = yaml.safe_load((q.dir / TODO_FILE).read_text())
    assert [r["id"] for r in rows] == [j.id for j in _jobs()]
    assert (q.dir / TODO_FILE).read_text().startswith("# Job queue")
    assert yaml.safe_load((q.dir / DONE_FILE).read_text()) is None
    assert not list(q.dir.glob(".*tmp*")) and not (q.dir / ".lock").exists()


def test_a_crash_between_writes_resolves_to_done(tmp_path):
    q = JobQueue(tmp_path)
    q.seed(_jobs())
    state = q.load()
    first = state.todo[0]
    done = DoneEntry(**first.as_job().model_dump(), finished="t", host="h", wall_s=1.0, attempts=1)
    q._write(DONE_FILE, [done])  # the done write landed, the todo write did not
    state = q.load()
    assert first.id in state.done_ids() and first.id not in {e.id for e in state.todo}
    dup = QueueState(todo=[first, first], done=[]).normalized()
    assert len(dup.todo) == 1


def test_run_all_in_dependency_order(tmp_path):
    q = JobQueue(tmp_path / "queue")
    q.seed(_jobs())
    fake = FakeExecutor()
    gpu = run_queue(q, _opts(tmp_path), L4, execute=fake, say=lambda s: None)
    assert gpu.done == [
        "pilot/generate/olmo3_7b_instruct/sft",
        "pilot/generate/olmo3_7b_instruct/rlvr",
    ]
    cpu = run_queue(q, _opts(tmp_path, "cpu"), None, execute=fake, say=lambda s: None)
    kinds = [c[0] for c in fake.calls]
    assert kinds == ["generate"] * 2 + ["verify", "check"] * 2 + ["metrics"] * 2
    assert len(cpu.done) == 6 and cpu.stop_reason == "no jobs left for this runtime"
    state = q.load()
    assert not state.todo and len(state.done) == 8
    assert state.done[0].gpu == "NVIDIA L4" and state.done[0].host == "me"
    # rerunning is a no-op: nothing left to run
    again = run_queue(q, _opts(tmp_path), L4, execute=fake, say=lambda s: None)
    assert again.done == [] and len(fake.calls) == 8


def test_cpu_jobs_wait_for_their_generation(tmp_path):
    q = JobQueue(tmp_path)
    q.seed(_jobs())
    fake = FakeExecutor()
    summary = run_queue(q, _opts(tmp_path, "cpu"), None, execute=fake, say=lambda s: None)
    assert fake.calls == [] and "6 waiting" in summary.stop_reason.replace(" for other jobs", "")


def test_failure_is_retried_once_then_moved_with_the_error(tmp_path):
    q = JobQueue(tmp_path)
    q.seed(_jobs())
    fake = FakeExecutor({("generate", "olmo3_7b_instruct/sft"): [1]})
    summary = run_queue(q, _opts(tmp_path, max_consecutive_failures=5), L4, execute=fake,
                        say=lambda s: None)  # fmt: skip
    # attempt 1 fails -> retried at once; attempt 2 fails -> failed; then rlvr runs
    assert [c[1] for c in fake.calls] == ["olmo3_7b_instruct/sft"] * 2 + ["olmo3_7b_instruct/rlvr"]
    assert summary.retried == ["pilot/generate/olmo3_7b_instruct/sft"]
    assert summary.failed == ["pilot/generate/olmo3_7b_instruct/sft"]
    failed = yaml.safe_load((q.dir / FAILED_FILE).read_text())
    assert failed[0]["id"] == "pilot/generate/olmo3_7b_instruct/sft" and failed[0]["attempts"] == 2
    err = failed[0]["error"]
    assert err["exit_code"] == 1 and err["message"] == "RuntimeError: CUDA out of memory"
    assert err["gpu"] == "NVIDIA L4" and err["log_tail"][-1].startswith("RuntimeError")
    # its verify and metrics jobs are blocked; the other model's go ahead
    cpu = run_queue(q, _opts(tmp_path, "cpu"), None, execute=fake, say=lambda s: None)
    assert cpu.done == [
        "pilot/verify/olmo3_7b_instruct/rlvr",
        "pilot/check/olmo3_7b_instruct/rlvr",
        "pilot/metrics/olmo3_7b_instruct/rlvr",
    ]
    assert "3 blocked by failed jobs" in cpu.stop_reason
    # retry puts it first again, with a fresh count
    assert q.retry() == ["pilot/generate/olmo3_7b_instruct/sft"]
    state = q.load()
    assert (
        state.todo[0].id == "pilot/generate/olmo3_7b_instruct/sft" and state.todo[0].attempts == 0
    )
    assert state.todo[0].last_error is not None and not state.failed


def test_consecutive_failures_stop_the_runner(tmp_path):
    q = JobQueue(tmp_path)
    q.seed(_jobs())
    fake = FakeExecutor({("generate", "olmo3_7b_instruct/sft"): [1],
                         ("generate", "olmo3_7b_instruct/rlvr"): [1]})  # fmt: skip
    summary = run_queue(q, _opts(tmp_path), L4, execute=fake, say=lambda s: None)
    assert len(fake.calls) == 2 and "2 failures in a row" in summary.stop_reason


def test_killed_session_resumes_the_same_job(tmp_path):
    q = JobQueue(tmp_path)
    q.seed(_jobs())
    crash = FakeExecutor(crash="generate:olmo3_7b_instruct/rlvr")
    with pytest.raises(KeyboardInterrupt):
        run_queue(q, _opts(tmp_path), L4, execute=crash, say=lambda s: None)
    state = q.load()
    assert state.done_ids() == {"pilot/generate/olmo3_7b_instruct/sft"}
    assert (
        state.todo[0].id == "pilot/generate/olmo3_7b_instruct/rlvr" and state.todo[0].attempts == 0
    )
    assert not list((q.dir / "leases").glob("*.json"))  # released on the way out
    fresh = FakeExecutor()
    run_queue(q, _opts(tmp_path), L4, execute=fresh, say=lambda s: None)
    assert fresh.calls == [("generate", "olmo3_7b_instruct/rlvr")]


def _plant_lease(q: JobQueue, job_id: str, host: str, age_s: float, pid: int = 1) -> None:
    beat = (datetime.now(UTC) - timedelta(seconds=age_s)).isoformat(timespec="seconds")
    path = lease_path(q.dir, job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(Lease(job_id, host, pid, beat, beat).__dict__))


def test_leases(tmp_path):
    q = JobQueue(tmp_path)
    q.seed(_jobs())
    sft, rlvr = "pilot/generate/olmo3_7b_instruct/sft", "pilot/generate/olmo3_7b_instruct/rlvr"
    _plant_lease(q, sft, "other-vm", age_s=30)  # a live session elsewhere holds sft
    fake = FakeExecutor()
    waits: list[float] = []
    summary = run_queue(q, _opts(tmp_path, wait_s=2.0), L4, execute=fake, sleep=waits.append,
                        say=lambda s: None)  # fmt: skip
    assert fake.calls == [("generate", "olmo3_7b_instruct/rlvr")]  # skipped sft, ran the next one
    assert waits == [1.0, 1.0] and "leased by other sessions" in summary.stop_reason
    _plant_lease(q, sft, "other-vm", age_s=3600)  # that session died an hour ago
    run_queue(q, _opts(tmp_path), L4, execute=fake, say=lambda s: None)
    assert fake.calls[-1] == ("generate", "olmo3_7b_instruct/sft")
    assert q.load().done_ids() >= {sft, rlvr}


def test_same_host_lease_is_live_only_while_its_process_runs(tmp_path):
    q = JobQueue(tmp_path)
    q.seed(_jobs())
    sft = "pilot/generate/olmo3_7b_instruct/sft"
    _plant_lease(q, sft, "me", age_s=0, pid=os.getpid())  # alive: skipped
    fake = FakeExecutor()
    run_queue(q, _opts(tmp_path, max_jobs=1), L4, execute=fake, say=lambda s: None)
    assert fake.calls == [("generate", "olmo3_7b_instruct/rlvr")]
    _plant_lease(q, sft, "me", age_s=0, pid=2**22 + 12345)  # no such process: taken at once
    run_queue(q, _opts(tmp_path, max_jobs=1), L4, execute=fake, say=lambda s: None)
    assert fake.calls[-1] == ("generate", "olmo3_7b_instruct/sft")


def test_hold_lease_heartbeats_and_releases(tmp_path):
    with hold_lease(tmp_path, "a/b", "me", heartbeat_s=0.05) as lease:
        first = read_lease(lease_path(tmp_path, "a/b"))
        assert first is not None and first.pid == os.getpid() and lease.host == "me"
        import time

        time.sleep(0.3)
    assert not lease_path(tmp_path, "a/b").exists()


def test_gpu_policy():
    t4 = parse_gpu_line("Tesla T4, 15360, 7.5")
    assert t4 == GpuInfo("Tesla T4", 15360, 7.5)
    ok, why = large_model_check(t4)
    assert not ok and "bf16" in why and "quantization" in why and "L4 or A100" in why
    assert large_model_check(L4)[0]
    assert large_model_check(GpuInfo("NVIDIA A100-SXM4-40GB", 40960, 8.0))[0]
    assert not large_model_check(None)[0]
    assert not large_model_check(GpuInfo("NVIDIA V100", 32768, 7.0))[0]
    assert not large_model_check(GpuInfo("NVIDIA A10G-small", 12000, 8.6))[0]
    assert parse_gpu_line("NVIDIA L4, 23034") == GpuInfo("NVIDIA L4", 23034, None)


def test_gpu_runner_refuses_a_t4_and_runs_nothing(tmp_path):
    q = JobQueue(tmp_path)
    q.seed(_jobs())
    fake = FakeExecutor()
    said: list[str] = []
    summary = run_queue(q, _opts(tmp_path), GpuInfo("Tesla T4", 15360, 7.5), execute=fake,
                        say=said.append)  # fmt: skip
    assert fake.calls == [] and summary.stop_reason.startswith("GPU refused")
    assert any("T4" in s and "bf16" in s for s in said)
    assert len(q.load().todo) == 8


def test_job_commands(tmp_path):
    jobs = {j.kind: j for j in _jobs()}
    opts = _opts(tmp_path, workers=3)
    gen = job_command(jobs["generate"], opts)
    assert gen[1:4] == ["-u", "-m", "homog.generate"] and "--output-root" in gen
    assert "--decoding" not in gen and "--limit" not in gen and "--reuse-only" not in gen
    assert job_command(jobs["verify"], opts)[-2:] == ["--workers", "3"]
    met = job_command(jobs["metrics"], opts)
    assert "--require-complete" in met and "--no-report" in met and "auto" in met
    assert job_command(jobs["check"], opts)[1:4] == ["-u", "-m", "homog.checks"]
    copy = jobs["generate"].model_copy(
        update={"decoders": ("native", "t06"), "limit": 2, "reuse_only": True}
    )
    cmd = job_command(copy, opts)
    assert cmd[-7:] == ["--decoding", "native", "--decoding", "t06", "--limit", "2", "--reuse-only"]
    chk = job_command(jobs["check"].model_copy(update={"decoders": ("native",), "limit": 2}), opts)
    assert chk[-2:] == ["--decoding", "native"] and "--limit" not in chk


def test_run_logged_tees_output_and_returns_the_exit_code(tmp_path):
    log = tmp_path / "logs" / "x.log"
    code, tail = run_logged(
        [sys.executable, "-c", "print('hello'); import sys; sys.exit(3)"], tmp_path,
        dict(os.environ), log,
    )  # fmt: skip
    assert code == 3 and tail == ["hello"]
    text = log.read_text()
    assert "hello" in text and "exit 3" in text


def test_cli_seed_and_status(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(REPO)
    root = tmp_path / "out"
    assert jobs_main(["--output-root", str(root), "seed", "--experiment", PILOT]) == 0
    assert "8 of 8 jobs added" in capsys.readouterr().out
    assert jobs_main(["--output-root", str(root), "seed", "--experiment", PILOT]) == 0
    assert "0 of 8 jobs added" in capsys.readouterr().out
    assert jobs_main(["--output-root", str(root), "status"]) == 0
    out = capsys.readouterr().out
    assert "8 todo, 0 done, 0 failed" in out
    assert "[cpu] pilot/verify/olmo3_7b_instruct/sft: waiting for pilot/generate" in out
    assert (root / "queue" / TODO_FILE).exists()
    assert TodoEntry.model_validate(yaml.safe_load((root / "queue" / TODO_FILE).read_text())[0])


def test_queue_is_a_reserved_run_name():
    from homog.generate.config import ExperimentConfig

    with pytest.raises(ValueError, match="reserved"):
        ExperimentConfig.model_validate(
            {"name": "queue", "backend": "vllm", "seed": 1, "k": 1, "decoders": ["native"],
             "models": [{"lineage": "x", "stage": "y"}], "tasks": [{"task": "math500"}]}
        )  # fmt: skip
