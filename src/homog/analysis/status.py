"""CLI: truncation status of a generation run; flags cells and queues reruns (D-045).

    python scripts/status.py --config configs/experiments/X.yaml [--output-root R]
        [--config-dir D] [--settings S] [--no-queue]

Reads the run's complete generation shards (verification is not needed), prints the
truncation rate of every model x format x task x decoder cell by the grading rule (base
few-shot text cut at its first stop sequence first), and flags cells above
`truncation.flag_rate` in configs/verify.yaml. For flagged cells it writes one rerun config
per model and budget to `<output_root>/reruns/<run>/`: only the truncated prompts, at the
larger budget, under the run name `<run>_rerun`. Rewriting an unchanged config is a no-op.
"""

from __future__ import annotations

import argparse
import shlex
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from homog.analysis.truncation import (
    CellStatus,
    plan_reruns,
    rerun_name,
    rerun_yaml,
    scan_run,
    status_table,
)
from homog.generate.config import RERUNS_DIR, load_experiment, resolve_output_root
from homog.generate.shards import MANIFEST, write_bytes_atomic
from homog.models.registry import load_model_registry
from homog.verify.config import load_verify_settings
from homog.verify.stage import VERDICTS_DIR

D012_MAX_MODEL_LEN = 4096


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="scripts/status.py", description="Truncation status of a run; queue reruns."
    )
    p.add_argument("--config", type=Path, required=True, help="the run's experiment YAML")
    p.add_argument("--output-root", default=None)
    p.add_argument("--config-dir", type=Path, default=None, help="default: the YAML's ../..")
    p.add_argument("--settings", type=Path, default=None, help="default: <config-dir>/verify.yaml")
    p.add_argument("--no-queue", action="store_true", help="print only; write no rerun configs")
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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
