"""Run one untrusted program in a sandboxed child process (D-041). Never runs code in this
process: every program gets a fresh interpreter in a fresh temporary directory, with

  - a wall-clock timeout enforced here (the whole process group is killed), plus a CPU-time
    limit and a watchdog inside the child, so an orphaned child also stops;
  - an address-space limit on Linux (Colab); macOS does not enforce one, so local runs rely on
    the timeout (recorded as `memory_limit_enforced`);
  - a file-size limit, no core dumps, a scrubbed environment (fixed PYTHONHASHSEED, single-
    threaded BLAS, HOME and TMPDIR inside the temporary directory), no stdin, discarded stdout;
  - HumanEval's reliability guard (os.kill, os.system, shutil.rmtree, subprocess.Popen, ...
    disabled) in the child.

This guards against accidents in model-written code, not against an adversary: there is no
network or filesystem isolation beyond the above.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CHILD = Path(__file__).with_name("_sandbox_child.py")
ExecOutcome = Literal["pass", "wrong_answer", "runtime_error", "timeout", "memory", "crashed"]


@dataclass(frozen=True)
class SandboxLimits:
    timeout_s: float
    memory_mb: int = 4096
    max_file_bytes: int = 16 * 1024 * 1024


@dataclass(frozen=True)
class ExecResult:
    outcome: ExecOutcome
    error: str | None
    failed_test_index: int | None
    wall_s: float


def memory_limit_enforced() -> bool:
    return platform.system() == "Linux"


def _env(workdir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _died(returncode: int, stderr_tail: str) -> ExecResult:
    if returncode == 124:  # the child's own watchdog
        return ExecResult("timeout", "watchdog", None, 0.0)
    if returncode == -signal.SIGXCPU:
        return ExecResult("timeout", "CPU time limit", None, 0.0)
    how = f"signal {-returncode}" if returncode < 0 else f"exit code {returncode}"
    detail = f"died without a result ({how})"
    if stderr_tail:
        detail += f": {stderr_tail}"
    return ExecResult("crashed", detail[:500], None, 0.0)


def run_program(
    solution: str, harness: str, limits: SandboxLimits, python: str = sys.executable
) -> ExecResult:
    """Run `solution`, then `harness` (which raises on a failed test), in a child process."""
    with tempfile.TemporaryDirectory(prefix="homog-sbx-") as workdir:
        job_path = Path(workdir, "job.json")
        result_path = Path(workdir, "result.json")
        nonce = uuid.uuid4().hex
        job = {
            "nonce": nonce,
            "solution": solution,
            "harness": harness,
            "timeout_s": limits.timeout_s,
            "memory_mb": limits.memory_mb,
            "max_file_bytes": limits.max_file_bytes,
        }
        job_path.write_text(json.dumps(job), encoding="utf-8")
        stderr_path = Path(workdir, "stderr.txt")
        start = time.monotonic()
        with stderr_path.open("wb") as err:
            proc = subprocess.Popen(
                [python, "-s", "-P", str(CHILD), str(job_path), str(result_path)],
                cwd=workdir,
                env=_env(workdir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err,
                start_new_session=True,
            )
            try:
                returncode = proc.wait(timeout=limits.timeout_s)
            except subprocess.TimeoutExpired:
                _kill_group(proc)
                return ExecResult("timeout", None, None, time.monotonic() - start)
            finally:
                if proc.poll() is None:
                    _kill_group(proc)
        wall = time.monotonic() - start
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)  # a leftover grandchild of the session
        result = None
        if result_path.exists():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                result = None
        if not isinstance(result, dict) or result.get("nonce") != nonce:
            tail = stderr_path.read_bytes()[-300:].decode("utf-8", "replace").strip()
            died = _died(returncode, tail.splitlines()[-1] if tail else "")
            return ExecResult(died.outcome, died.error, None, wall)
        return ExecResult(result["outcome"], result["error"], result["failed_test_index"], wall)
