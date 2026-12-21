"""Checks a Colab session runs before it claims a job (D-074): the GPU, Drive write access, and
access to the gated Llama 3.1 checkpoint with this user's HF_TOKEN.

    python -m homog.jobs.preflight --resource gpu|cpu [--output-root R]

Exit 0 when the session may run its jobs. A missing Llama licence fails only when the queue
gives this platform a Tulu job (they run on Modal unless moved, D-072); otherwise it warns.
"""

from __future__ import annotations

import argparse
import os
import secrets
import socket
import sys
from collections.abc import Sequence
from pathlib import Path

from homog.generate.config import OUTPUT_ROOT_ENV, QUEUE_DIR
from homog.jobs.gpu import large_model_check, query_gpu
from homog.jobs.queue import JobQueue
from homog.models.registry import load_model_registry

GATED_LINEAGE = "tulu3_8b"  # its base is meta-llama/Llama-3.1-8B, gated (D-022)


def check_gpu(resource: str) -> tuple[bool, str]:
    gpu = query_gpu()
    if resource == "cpu":
        return True, f"GPU: {gpu.name if gpu else 'none'} (a CPU session needs none)"
    ok, why = large_model_check(gpu)
    name = f"{gpu.name}, {gpu.memory_mib} MiB" if gpu else "none"
    return ok, f"GPU: {name}: " + ("ok for bf16 7-8B jobs" if ok else why)


def check_drive(root: Path) -> tuple[bool, str]:
    """Write, read back and remove a small file in the queue folder."""
    probe = root / QUEUE_DIR / ".preflight" / f"{socket.gethostname()}-{os.getpid()}.txt"
    token = secrets.token_hex(8)
    try:
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text(token, encoding="utf-8")
        ok = probe.read_text(encoding="utf-8") == token
        probe.unlink()
    except OSError as exc:
        return False, f"Drive: cannot write {probe.parent} ({exc}). Is DRIVE_ROOT right, and is " \
                      "the shared folder's shortcut in your Drive with edit access?"  # fmt: skip
    return ok, f"Drive: {root} is writable" if ok else f"Drive: {probe} read back wrong"


def check_llama(repo: Path) -> tuple[bool, str]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    st = load_model_registry(repo / "configs" / "models.yaml").lineages[GATED_LINEAGE].stage("base")
    token = os.environ.get("HF_TOKEN")
    if not token:
        return False, f"Llama: HF_TOKEN is not set (needed for {st.model_id})"
    try:
        # a gated repo's metadata is public; its files are not
        hf_hub_download(st.model_id, "config.json", revision=st.revision, token=token)
    except (GatedRepoError, RepositoryNotFoundError):
        return False, (f"Llama: this HF_TOKEN's account has no access to {st.model_id}. Request "
                       f"it on its Hub page while signed in to that account.")  # fmt: skip
    except Exception as exc:  # network and the like
        return False, f"Llama: could not check {st.model_id} ({type(exc).__name__}: {exc})"
    return True, f"Llama: access to {st.model_id}@{st.revision[:12]} ok"


def needs_llama(root: Path, platform: str) -> bool:
    qdir = root / QUEUE_DIR
    if not (qdir / "jobs_todo.yaml").exists():
        return False
    return any(e.resource == "gpu" and e.lineage == GATED_LINEAGE and e.platform == platform
               for e in JobQueue(qdir).load().todo)  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--resource", choices=["gpu", "cpu"], required=True)
    p.add_argument("--output-root", default=os.environ.get(OUTPUT_ROOT_ENV))
    p.add_argument("--platform", default="colab")
    args = p.parse_args(argv)
    if not args.output_root:
        raise SystemExit(f"set --output-root or {OUTPUT_ROOT_ENV}")
    root = Path(args.output_root)
    repo = Path(__file__).resolve().parents[3]
    failed = False
    for ok, msg in (check_gpu(args.resource), check_drive(root)):
        print(("ok    " if ok else "FAIL  ") + msg)
        failed |= not ok
    ok, msg = check_llama(repo)
    hard = needs_llama(root, args.platform) and args.resource == "gpu"
    print(("ok    " if ok else "FAIL  " if hard else "warn  ") + msg)
    if not ok and not hard:
        print("      (no Tulu job is queued for Colab now; one moved from Modal would need it)")
    failed |= hard and not ok
    print("preflight " + ("FAILED: fix the above before running jobs" if failed else "passed"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
