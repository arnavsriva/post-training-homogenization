#!/usr/bin/env python
"""Render the exact model inputs of an experiment for inspection, without loading weights.

Downloads only tokenizer and generation-config files, so it runs on the CPU machine. Use it
before spending GPU time to check every checkpoint's chat template, prefill, stop strings and
stop token ids.

Usage:
    python scripts/preview_inputs.py \
        --experiment configs/experiments/throughput_olmo_instruct.yaml --out outputs/preview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from homog.generate.config import load_experiment
from homog.generate.plan import resolve_model
from homog.generate.runner import default_services, encode_inputs, load_registries, select_tasks

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "preview")
    p.add_argument("--n", type=int, default=1, help="prompts shown per task")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_experiment(args.experiment)
    regs = load_registries(args.config_dir)
    services = default_services(config)
    tasks = select_tasks(config, regs, services)
    for ref in config.models:
        spec = resolve_model(ref, regs.models)
        sha = services.resolve_sha(spec.model_id, spec.revision)
        encoder = services.make_encoder(spec.model_id, sha)
        for fmt in spec.formats:
            lines = [
                f"model: {spec.model_id}@{spec.revision} (sha {sha})",
                f"lineage/stage: {spec.lineage}/{spec.stage} ({spec.kind})  prompt_format: {fmt}",
                f"stop_token_ids: {list(encoder.stop_token_ids)}",
                "",
            ]
            own = set(config.tasks_for(ref))  # a model can run a subset of the tasks
            for td in (t for t in tasks.values() if t.task in own):
                enc = encode_inputs(spec, fmt, encoder, regs, td, config)
                longest = max(enc.values(), key=lambda e: len(e.token_ids))
                lines.append(
                    f"### {td.dir_name}: {len(td.prompts)} prompts, longest input "
                    f"{len(longest.token_ids)} tokens (max_tokens {longest.max_tokens})"
                )
                for p in td.prompts[: args.n]:
                    e = enc[p.id]
                    lines += [
                        f"=== {td.dir_name} {p.id}: {len(e.token_ids)} input tokens, "
                        f"max_tokens {e.max_tokens}, stop {list(e.model_input.stop)!r}",
                        e.model_input.text + "<<<END OF INPUT>>>",
                        "",
                    ]
            out = args.out / f"{spec.slug_for(fmt)}.txt"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("\n".join(lines), encoding="utf-8")
            print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
