"""List a task's prompts in their fixed order, with stable ids (pilots and spot checks).

python -m homog.tasks --task math500 [--split SPLIT] [--limit N] [--jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from homog.models.registry import load_dataset_registry
from homog.tasks.loading import load_task_prompts


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m homog.tasks", description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--split", default=None, help="default: the dataset's default split")
    p.add_argument("--limit", type=int, default=None, help="first N prompts only")
    p.add_argument("--jsonl", action="store_true", help="one JSON object per prompt")
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    args = p.parse_args(argv)
    entry = load_dataset_registry(args.config_dir / "datasets.yaml").get(args.task)
    prompts = load_task_prompts(entry, args.split, limit=args.limit)
    for q in prompts:
        if args.jsonl:
            meta = {k: v for k, v in q.metadata.items() if k not in ("test", "reference")}
            row = {"id": q.id, "task": q.task, "split": q.split, "text": q.text, "metadata": meta}
            print(json.dumps(row, ensure_ascii=False))
        else:
            first_line = q.text.strip().splitlines()[0] if q.text.strip() else ""
            print(f"{q.id}\t{first_line[:100]}")
    print(f"{len(prompts)} prompts ({entry.repo_id}@{entry.revision[:12]})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
