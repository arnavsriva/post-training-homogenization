"""Child process of the code sandbox (D-041). Standalone: standard library only, never imports
`homog`, and is run as a script by homog.verify.sandbox:

    python -s -P _sandbox_child.py JOB.json RESULT.json

It applies resource limits, starts a wall-clock watchdog, pre-imports numpy (the EvalPlus
harness needs it), disables destructive functions (the reliability guard of OpenAI's HumanEval
and EvalPlus), then runs the solution and the test harness in separate namespaces: the harness
sees every name the solution defines, but its own helpers (`assertion`, `ref_func`, `inputs`,
...) never replace the solution's globals. The outcome goes to RESULT.json with the job's
nonce; a missing or foreign result means the process died (crash, exit, kill).
"""

import builtins
import faulthandler
import json
import os
import platform
import sys
import threading
import traceback

_exit = os._exit  # kept before the guard removes nothing we need


class _Sink:
    def write(self, s):
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False


def _limits(memory_mb, cpu_s, max_file_bytes):
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if platform.system() == "Linux":  # macOS does not enforce address-space limits
        limit = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))


def _guard():
    """Disable functions that could damage the machine (HumanEval's reliability_guard)."""
    import shutil
    import subprocess

    builtins.exit = None
    builtins.quit = None
    builtins.help = None
    for name in (
        "kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid", "fork",
        "forkpty", "killpg", "rename", "renames", "truncate", "replace", "unlink", "fchmod",
        "fchown", "chmod", "chown", "chroot", "lchflags", "lchmod", "lchown", "chdir",
    ):  # fmt: skip
        if hasattr(os, name):
            setattr(os, name, None)
    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None
    subprocess.Popen = None
    for mod in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        sys.modules[mod] = None


def _failed_index(tb):
    """The harness loop's test index `i` at the point of failure, if visible."""
    index = None
    while tb is not None:
        frame = tb.tb_frame
        if frame.f_code.co_filename == "<harness>" and isinstance(frame.f_locals.get("i"), int):
            index = frame.f_locals["i"]
        tb = tb.tb_next
    return index


def _origin(tb):
    last = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename in ("<solution>", "<harness>"):
            last = tb.tb_frame.f_code.co_filename
        tb = tb.tb_next
    return last


def main():
    job_path, result_path = sys.argv[1], sys.argv[2]
    with open(job_path, encoding="utf-8") as fh:
        job = json.load(fh)
    nonce = job["nonce"]

    def finish(outcome, error=None, failed_index=None, phase=None):
        with open(result_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "nonce": nonce,
                    "outcome": outcome,
                    "error": error,
                    "failed_test_index": failed_index,
                    "phase": phase,
                },
                fh,
            )
        _exit(0)

    _limits(job["memory_mb"], int(job["timeout_s"]) + 2, job["max_file_bytes"])
    watchdog = threading.Timer(job["timeout_s"] + 1.0, lambda: _exit(124))
    watchdog.daemon = True
    watchdog.start()
    faulthandler.enable(file=sys.__stderr__)
    import numpy  # noqa: F401  (the harness imports it; loading it before the guard is safe)

    sys.stdout = _Sink()
    sys.stderr = _Sink()
    _guard()
    solution_ns = {"__name__": "__solution__", "__builtins__": builtins}
    phase = "solution"
    try:
        exec(compile(job["solution"], "<solution>", "exec"), solution_ns)
        phase = "harness"
        harness_ns = dict(solution_ns)
        harness_ns["__name__"] = "__harness__"
        exec(compile(job["harness"], "<harness>", "exec"), harness_ns)
    except MemoryError:
        finish("memory", "MemoryError", None, phase)
    except RecursionError as e:
        finish("runtime_error", f"RecursionError: {e}"[:500], _failed_index(e.__traceback__), phase)
    except AssertionError as e:
        tb = e.__traceback__
        kind = "wrong_answer" if _origin(tb) == "<harness>" else "runtime_error"
        finish(kind, f"AssertionError: {e}"[:500], _failed_index(tb), phase)
    except BaseException as e:
        tb = e.__traceback__
        summary = traceback.format_exception_only(type(e), e)[-1].strip()
        finish("runtime_error", summary[:500], _failed_index(tb), phase)
    finish("pass")


if __name__ == "__main__":
    main()
