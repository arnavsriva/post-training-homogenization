"""CLI: status of both platforms (D-067, D-072), and the truncation status of a run (D-045).

    python scripts/status.py [--plan configs/queue.yaml] [--output-root R] [--used U]
        [--budget B] [--modal-live] [--config configs/experiments/X.yaml [--config-dir D]
        [--settings S] [--no-queue]]

Status (always, homog.analysis.platforms): jobs done, pending and pending-copy per platform;
Colab: units used so far from <output_root>/usage.jsonl (or --used, the figure Colab shows),
the projected units and GPU hours for what is left, the finish date at the current pace;
Modal: dollars spent (the ledger in <output_root>/modal/, or the Volume's with --modal-live),
the projected dollars and GPU hours left, the finish date. Loud warnings when Colab's
projection exceeds its units, Modal's may pass its cap, the Modal share is unfinished 36 hours
after its launch, or Modal jobs failed.

Truncation (with --config): reads the run's complete generation shards (verification is not
needed), prints the truncation rate of every model x format x task x decoder cell by the
grading rule (base few-shot text cut at its first stop sequence first), and flags cells above
`truncation.flag_rate` in configs/verify.yaml. For flagged cells it writes one rerun config
per model and budget to `<output_root>/reruns/<run>/`: only the truncated prompts, at the
larger budget, under the run name `<run>_rerun`. Rewriting an unchanged config is a no-op.
"""

from __future__ import annotations

import argparse
import os
import shlex
import tempfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from homog.analysis.platforms import (
    colab_section,
    job_lines,
    modal_section,
    utc_now,
    warning_block,
)
from homog.analysis.truncation import (
    CellStatus,
    plan_reruns,
    rerun_name,
    rerun_yaml,
    scan_run,
    status_table,
)
from homog.generate.config import (
    OUTPUT_ROOT_ENV,
    QUEUE_DIR,
    RERUNS_DIR,
    load_experiment,
    resolve_output_root,
)
from homog.generate.shards import MANIFEST, write_bytes_atomic
from homog.generate.usage import load_compute_rates, read_all_usage
from homog.jobs.plan import plan_jobs
from homog.jobs.queue import JobQueue
from homog.modal_share.ledger import MODAL_DIR, read_ledger
from homog.modal_share.settings import load_modal_settings
from homog.models.registry import load_model_registry
from homog.sync.stores import ModalStore
from homog.verify.config import load_verify_settings
from homog.verify.stage import VERDICTS_DIR

D012_MAX_MODEL_LEN = 4096


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="scripts/status.py", description="Truncation status of a run; queue reruns."
    )
    p.add_argument("--plan", type=Path, default=Path("configs/queue.yaml"))
    p.add_argument("--queue-dir", type=Path, default=None, help="default: <output_root>/queue")
    p.add_argument("--used", type=float, default=None, help="units used, as Colab shows them")
    p.add_argument("--budget", type=float, default=None, help="default: compute.yaml's")
    p.add_argument("--no-budget", action="store_true", help="skip the budget section")
    p.add_argument("--gpu", default=None, help="reference GPU (default: compute.yaml's prior)")
    p.add_argument("--config", type=Path, default=None, help="a run's YAML: truncation status")
    p.add_argument("--output-root", default=None)
    p.add_argument("--config-dir", type=Path, default=None, help="default: the YAML's ../..")
    p.add_argument("--settings", type=Path, default=None, help="default: <config-dir>/verify.yaml")
    p.add_argument("--no-queue", action="store_true", help="print only; write no rerun configs")
    p.add_argument("--modal-live", action="store_true",
                   help="read the Modal ledger from the Volume (needs the modal CLI)")  # fmt: skip
    return p


def _config_dir(config_path: Path) -> Path:
    candidate = config_path.resolve().parent.parent
    return candidate if (candidate / "models.yaml").exists() else Path.cwd() / "configs"


def _rerun_state(root: Path, run: str, cell: CellStatus, queued: dict[CellStatus, Path]) -> str:
    """How far a flagged cell's rerun has got."""
    rel = Path(rerun_name(run), cell.unit.model_dir, cell.unit.task_dir, cell.unit.decoding)
    if (root / VERDICTS_DIR / rel / MANIFEST).exists():
        return "verified"
    if (root / rel / MANIFEST).exists():
        return "generated"
    if cell not in queued:
        return "not queued"  # see the notes
    return "queued" if queued[cell].exists() else "to queue"


def budget_main(args: argparse.Namespace) -> None:
    root_s = args.output_root or os.environ.get(OUTPUT_ROOT_ENV)
    if not root_s:
        raise SystemExit(f"set --output-root or {OUTPUT_ROOT_ENV}")
    root = Path(root_s).expanduser()
    repo = Path.cwd()
    queue = JobQueue(args.queue_dir or root / QUEUE_DIR)
    jobs = plan_jobs(args.plan, repo)
    rates = load_compute_rates(args.plan.resolve().parent / "compute.yaml")
    budget = args.budget if args.budget is not None else rates.budget_units
    if budget is None:
        raise SystemExit("no budget: pass --budget or set budget_units in compute.yaml")
    state, stops = queue.load(), queue.stops()
    usage = read_all_usage(root)
    settings = load_modal_settings(args.plan.resolve().parent / "modal.yaml")
    now = utc_now()
    jl, pending = job_lines(state, jobs)
    print(f"== Jobs per platform: {args.plan}; output root {root} ==")
    print("\n".join(jl + pending))
    print()
    colab, _ = colab_section(args.plan, jobs, state, stops, usage, root, repo, rates, budget,
                             args.used, args.gpu, now)  # fmt: skip
    print("\n".join(colab))
    print()
    with tempfile.TemporaryDirectory() as tmp:
        ledger_root, source = root, f"Drive ({root / MODAL_DIR}, as of the last sync)"
        if args.modal_live:
            ledger_root, source = Path(tmp), f"the Volume {settings.output_volume} (live)"
            store = ModalStore(settings.output_volume, repo / "modal_app.py")
            inv = store.inventory([MODAL_DIR, "usage/modal"], "none")
            store.fetch(list(inv.files), inv.files, ledger_root)
            usage = usage + read_all_usage(ledger_root)
            # the test job's throughput, which the admission also projects with (D-075)
            test = ModalStore(settings.output_volume, repo / "modal_app.py",
                              prefix=settings.test.root)  # fmt: skip
            tinv = test.inventory(["usage/modal"], "none")
            test.fetch(list(tinv.files), tinv.files, ledger_root / "test")
            usage = usage + read_all_usage(ledger_root / "test")
        lines, warn = modal_section(jobs, read_ledger(ledger_root, now), settings, root, repo,
                                    rates, usage, source, plan_path=args.plan)  # fmt: skip
    print("\n".join(lines + warning_block(warn)))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.no_budget:
        budget_main(args)
    if args.config is None:
        return 0
    print()
    config = load_experiment(args.config)
    config_dir = args.config_dir or _config_dir(args.config)
    settings = load_verify_settings(args.settings or config_dir / "verify.yaml")
    limits = settings.truncation
    root = resolve_output_root(args.output_root, config)
    cells = scan_run(root, config.name, settings.grading)
    if not cells:
        raise SystemExit(f"no complete generation shards under {root / config.name}")

    flagged = [c for c in cells if c.flagged(limits.flag_rate)]
    models = load_model_registry(config_dir / "models.yaml")
    reruns, notes = plan_reruns(config, cells, models, limits) if flagged else ([], [])
    out_dir = root / RERUNS_DIR / config.name
    if not args.no_queue:
        for r in reruns:
            path, text = out_dir / r.file_name, rerun_yaml(r, config.name)
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                write_bytes_atomic(path, text.encode())
    queued = {c: out_dir / r.file_name for r in reruns for c in r.cells}

    table = status_table(cells, limits.flag_rate)
    table["rerun"] = [
        _rerun_state(root, config.name, c, queued) if c in flagged else "" for c in cells
    ]
    print(f"Truncation status of {config.name} (flag: above {limits.flag_rate:.0%} of samples)")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(f"\n{len(flagged)} of {len(cells)} cells flagged.")
    for note in notes:
        print(f"note: {note}")
    for r in reruns:
        c = r.config
        verb = "would queue" if args.no_queue else "queued"
        print(
            f"{verb} {out_dir / r.file_name} ({r.n_prompts} prompts, max_new_tokens "
            f"{c.max_new_tokens}, max_model_len {c.max_model_len})"
        )
        if c.max_model_len > D012_MAX_MODEL_LEN:
            print(
                f"  max_model_len {c.max_model_len} is above D-012's {D012_MAX_MODEL_LEN}, so the "
                "rerun gets the full budget; D-045 needs the author's OK for this"
            )
    if reruns and not args.no_queue:
        q = shlex.quote
        common = f"--output-root {q(str(root))} --config-dir {q(str(config_dir))}"
        verdicts = root / VERDICTS_DIR
        print("\nthen, for each queued config:")
        print(f"  python -m homog.generate --config <queued yaml> {common}")
        print(f"  python -m homog.verify --config <queued yaml> {common}")
        print(
            "  python scripts/summarize_verdicts.py "
            f"--verdict-dir {q(str(verdicts / config.name))} "
            f"--rerun-dir {q(str(verdicts / rerun_name(config.name)))}"
        )
    return 0
