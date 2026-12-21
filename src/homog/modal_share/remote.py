"""What modal_app.py's functions do inside their containers (D-075). Each takes the Volume's
mount point and the repo's, and the Modal calls it needs (commit, spawn) as callables, so the
logic is tested offline.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from homog.generate.usage import load_compute_rates, read_all_usage
from homog.jobs.plan import plan_jobs
from homog.modal_share.admission import decide, decision_lines, lost_for_good, modal_jobs, project
from homog.modal_share.job import JobSpec, run_modal_job, summarize_call
from homog.modal_share.ledger import (
    LAUNCH_FILE,
    admitted_path,
    modal_dir,
    now_iso,
    read_ledger,
    rejected_path,
    write_once,
)
from homog.modal_share.settings import ModalSettings, load_modal_settings
from homog.sync.inventory import Inventory, scan

PLAN = "configs/queue.yaml"


def settings_of(repo: Path) -> ModalSettings:
    return load_modal_settings(repo / "configs" / "modal.yaml")


def gpu_name() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else None


def environment(repo: Path | None = None) -> dict[str, Any]:
    """Python and the pinned packages as the job's subprocess sees them (D-072: the Modal image
    and Colab run the same pins), and with `repo`, whether the secret's HF_TOKEN can read the
    gated Llama 3.1 base (the Tulu chain's base stage runs on Modal)."""
    code = ("import importlib.metadata as m, json, platform; print(json.dumps({'python': "
            "platform.python_version(), **{p: m.version(p) for p in ('torch', 'transformers', "
            "'vllm', 'numpy', 'protobuf', 'huggingface_hub', 'pydantic')}}))")  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    env = json.loads(out.stdout) if out.returncode == 0 else {"error": out.stderr[-500:]}
    env["hf_token_set"] = bool(os.environ.get("HF_TOKEN"))  # whether, never the value
    if repo is not None:
        from homog.jobs.preflight import check_llama

        env["llama_ok"], env["llama"] = check_llama(repo)
        env["hf_token_valid"], env["hf_token_shape"] = _token_check()
    return env


TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_TOKEN",
              "HF_HUB_TOKEN")  # fmt: skip


def _token_check() -> tuple[bool | None, dict[str, Any]]:
    """Whether the Hub accepts HF_TOKEN, and its shape for diagnosis: never the value, its
    length or the account, only whether it looks like a Hub token."""
    token = os.environ.get("HF_TOKEN")
    shape: dict[str, Any] = {"vars_set": [v for v in TOKEN_VARS if os.environ.get(v)]}
    if not token:
        return None, shape
    shape.update({
        "starts_hf_": token.strip().strip("'\"").startswith("hf_"),
        "surrounding_whitespace": token != token.strip(),
        "quoted": token.strip()[:1] in "'\"" and token.strip()[-1:] in "'\"",
        "plausible_length": 30 <= len(token.strip()) <= 60,
    })  # fmt: skip
    import urllib.error
    import urllib.request

    req = urllib.request.Request("https://huggingface.co/api/whoami-v2",
                                 headers={"Authorization": f"Bearer {token}"})  # fmt: skip
    try:
        with urllib.request.urlopen(req, timeout=30) as r:  # the body (the account) is not read
            shape["whoami_http"] = r.status
            return r.status == 200, shape
    except urllib.error.HTTPError as exc:
        shape["whoami_http"] = exc.code
        return False, shape
    except (urllib.error.URLError, TimeoutError) as exc:
        shape["whoami_http"] = f"no response ({type(exc).__name__})"
        return None, shape


def run_job(
    spec: dict[str, Any],
    volume_root: Path,
    repo: Path,
    commit: Callable[[], None],
    admit_next: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """One job; then the admission runs again, since this job's unspent allowance is free."""
    s = JobSpec.from_dict(spec)
    rec = run_modal_job(s, volume_root, repo, settings_of(repo), gpu_name(), commit)
    print("\n".join(summarize_call(rec)), flush=True)
    if s.hand_over and admit_next is not None:
        admit_next()
    return rec


def admit(
    mode: str,
    volume_root: Path,
    repo: Path,
    spawn: Callable[[dict[str, Any]], Any],
    commit: Callable[[], None],
) -> str:
    """mode "plan": the decisions only. "launch": write them and spawn the admitted jobs."""
    settings = settings_of(repo)
    compute = load_compute_rates(repo / "configs" / "compute.yaml")
    jobs = plan_jobs(repo / PLAN, repo)
    cands = modal_jobs(repo / PLAN, jobs)
    ledger = read_ledger(volume_root)
    if mode == "launch":
        for jid in lost_for_good(ledger):
            write_once(rejected_path(volume_root, jid), {
                "job_id": jid, "to": "colab", "time": now_iso(),
                "reason": "lost on Modal: no heartbeat for an hour"})  # fmt: skip
        ledger = read_ledger(volume_root)
    usage = read_all_usage(volume_root) + read_all_usage(volume_root / settings.test.root)
    proj = project([j for j, _ in cands], volume_root, repo, settings, compute, usage)
    decisions = decide(cands, proj, ledger, settings)
    lines = [f"== Modal share ({mode}): cap ${settings.spend_cap_usd:g}, reserve "
             f"${settings.reserve_usd:g}, allowance {settings.allowance_factor:g} x the high "
             f"projection on {settings.gpu[0]} ==",
             f"spent ${ledger.spent_usd:.2f} (metered), committed ${ledger.committed_usd:.2f}, "
             f"free ${ledger.available_usd(settings):.2f}", ""]  # fmt: skip
    lines += decision_lines(decisions, proj)
    if mode != "launch":
        return "\n".join(lines)
    write_once(modal_dir(volume_root) / LAUNCH_FILE, {"time": now_iso(), "plan": PLAN})
    by_id = {j.id: j for j, _ in cands}
    spawned = []
    for d in decisions:
        if d.action == "admit" and d.usd is not None and d.allowance_usd is not None:
            rec = {"job_id": d.job_id, "time": now_iso(), "projected_usd": list(d.usd),
                   "allowance_usd": d.allowance_usd, "spent_before": ledger.spent_usd}  # fmt: skip
            if write_once(admitted_path(volume_root, d.job_id), rec):
                commit()
                spawn(JobSpec(by_id[d.job_id], "", d.usd, d.allowance_usd).to_dict())
                spawned.append(d.job_id)
        elif d.action == "reject":
            moved = {"job_id": d.job_id, "to": "colab", "time": now_iso(), "reason": d.reason}
            write_once(rejected_path(volume_root, d.job_id), moved)
    commit()
    lines += ["", f"spawned {len(spawned)} jobs"]
    return "\n".join(lines)


def test_spec(volume_root: Path, repo: Path, commit: Callable[[], None]) -> dict[str, Any]:
    """The test job (configs/modal.yaml `test`) under its own id and output root; admitted on
    the same rule as the share, so its cost counts against the cap."""
    settings = settings_of(repo)
    t = settings.test
    jobs = {j.id: j for j in plan_jobs(repo / PLAN, repo)}
    job = jobs[t.job].model_copy(update={"id": f"{t.root}/{t.job}", "limit": t.limit})
    compute = load_compute_rates(repo / "configs" / "compute.yaml")
    usage = read_all_usage(volume_root / t.root)
    p = project([job], volume_root / t.root, repo, settings, compute, usage)[job.id]
    usd = p.usd[settings.gpu[0]]
    allowance = settings.allowance_factor * usd[1]
    ledger = read_ledger(volume_root)
    if allowance > ledger.available_usd(settings):
        raise RuntimeError(f"the test's allowance ${allowance:.2f} does not fit under the cap")
    write_once(admitted_path(volume_root, job.id), {
        "job_id": job.id, "time": now_iso(), "projected_usd": list(usd),
        "allowance_usd": allowance, "spent_before": ledger.spent_usd})  # fmt: skip
    commit()
    return JobSpec(job, t.root, usd, allowance, hand_over=False).to_dict()


def inventory(volume_root: Path, prefix: str, only: Sequence[str], hashes: str) -> dict[str, Any]:
    base = volume_root / prefix if prefix else volume_root
    if not base.exists():
        return Inventory().to_json()
    return scan(base, list(only) or None, hashes).to_json()


def pack(volume_root: Path, prefix: str, rels: Sequence[str]) -> bytes:
    """The listed files as one tar (paths relative to the prefix)."""
    base = (volume_root / prefix if prefix else volume_root).resolve()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for rel in rels:
            path = (base / rel).resolve()
            if base not in path.parents or not path.is_file():
                raise ValueError(f"not a file under {base}: {rel}")
            tf.add(path, arcname=rel, recursive=False)
    return buf.getvalue()
