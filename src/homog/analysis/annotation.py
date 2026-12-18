"""Human validation of the strategy metrics: pair sampling and agreement statistics (D-053).

Making the set. Candidates are pairs of distinct correct solutions to the same problem from the
same cell (checkpoint, format, decoder): the unit the strategy metrics count within. Code pairs
show the verifier's extracted programs; math pairs show the graded responses. Exact duplicates
are left out (they are trivially "same" and would inflate agreement); pairs that differ only in
names or formatting are kept, since telling them apart is the metric's job. Sampling is
stratified by (lineage, stage): strata take turns, one pair at a time, so each gets an equal
share and a stratum that runs out hands its share to the rest. Within a stratum, problems take
turns too, so no single problem dominates. The output order is shuffled, labels A/B are
randomized, and the stage of each pair is kept only in the hidden key.

Scoring. Cohen's kappa (Cohen 1960, Educational and Psychological Measurement 20(1):37-46)
between annotators on the pairs both labeled; the human majority is the label they agree on
(two annotators: disagreements are left out and counted; three or more: the strict majority).
Each automatic judgment ("same strategy" or not) is compared with the majority by accuracy,
kappa and the confusion counts.
"""

from __future__ import annotations

import csv
import itertools
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from homog.generate.shards import MANIFEST, read_jsonl, shard_is_complete, shard_paths
from homog.metrics.prompt_metrics import Sample, correct_samples
from homog.metrics.stage import to_samples
from homog.models.registry import DatasetRegistry
from homog.verify.stage import VERDICTS_DIR, GenUnit, discover_units, task_split

Domain = Literal["code", "math"]
DOMAIN_TASKS: dict[str, tuple[str, ...]] = {
    "code": ("humanevalplus", "mbppplus"),
    "math": ("math500",),
}
ANNOTATOR_COLUMNS = ["pair_id", "problem", "sol_a", "sol_b", "same_strategy", "notes"]


@dataclass(frozen=True)
class Candidate:
    """One pair of distinct correct solutions from one cell, with its hidden provenance."""

    domain: str
    task: str
    split: str
    prompt_id: str
    lineage: str
    stage: str
    stage_kind: str
    rl_step: int | None
    model_id: str
    revision: str
    prompt_format: str
    decoding: str
    generation_shard: int
    sample_a: int
    sample_b: int
    sol_a: str
    sol_b: str

    @property
    def stratum(self) -> tuple[str, str]:
        return (self.lineage, self.stage)


def solution_text(sample: Sample, domain: Domain) -> str | None:
    return sample.program if domain == "code" else sample.text


def unit_candidates(
    records: Sequence[Mapping],
    verdicts: Mapping[tuple[str, int], Mapping],
    domain: Domain,
    split: str,
    include_truncated: bool,
    extra_stops: Sequence[str] = (),
) -> list[Candidate]:
    """All candidate pairs of one generation shard."""
    first: dict[str, Mapping] = {}
    for r in records:
        first.setdefault(r["prompt_id"], r)
    out = []
    for pid, samples in to_samples(records, verdicts, extra_stops).items():
        correct = correct_samples(samples, include_truncated) or []
        sols = [(s.sample_idx, t) for s in correct if (t := solution_text(s, domain))]
        r = first[pid]
        for (ia, a), (ib, b) in itertools.combinations(sols, 2):
            if a.strip() == b.strip():
                continue
            out.append(
                Candidate(
                    domain=domain,
                    task=r["task"],
                    split=split,
                    prompt_id=pid,
                    lineage=r["lineage"],
                    stage=r["stage"],
                    stage_kind=r["stage_kind"],
                    rl_step=r["rl_step"],
                    model_id=r["model_id"],
                    revision=r["revision"],
                    prompt_format=r["prompt_format"],
                    decoding=r["decoding"]["name"],
                    generation_shard=-1,
                    sample_a=ia,
                    sample_b=ib,
                    sol_a=a,
                    sol_b=b,
                )
            )
    return out


def collect_candidates(
    root: Path,
    run: str,
    datasets: DatasetRegistry,
    domain: Domain,
    include_truncated: bool,
    select: Callable[[GenUnit, str], bool] = lambda unit, task: True,
    extra_stops: Callable[[str], Sequence[str]] = lambda task: (),
) -> list[Candidate]:
    """Candidate pairs from every verified shard of the domain's tasks in a run."""
    import json

    out: list[Candidate] = []
    for unit in discover_units(root, run):
        task, split = task_split(unit.task_dir, datasets)
        if task not in DOMAIN_TASKS[domain] or not select(unit, task):
            continue
        vdir = root / VERDICTS_DIR / unit.rel
        if not (vdir / MANIFEST).exists():
            continue
        gen = json.loads((unit.path / MANIFEST).read_text(encoding="utf-8"))
        ver = json.loads((vdir / MANIFEST).read_text(encoding="utf-8"))
        for key, entry in sorted(gen["shards"].items()):
            index, ids = int(key), entry["prompt_ids"]
            ventry = ver["shards"].get(key)
            if (
                ventry is None
                or ventry.get("source", {}).get("generation_jsonl_sha256")
                != entry["jsonl"]["sha256"]
                or not shard_is_complete(vdir, ver, index, ids)
            ):
                continue
            records = read_jsonl(shard_paths(unit.path, index)[0])
            vrows = read_jsonl(shard_paths(vdir, index)[0])
            verdicts = {(v["prompt_id"], v["sample_idx"]): v for v in vrows}
            for c in unit_candidates(
                records, verdicts, domain, split, include_truncated, extra_stops(task)
            ):
                out.append(Candidate(**{**asdict(c), "generation_shard": index}))
    return out


def stratified_sample(candidates: Sequence[Candidate], n: int, seed: int) -> list[Candidate]:
    """Up to n pairs, strata and (within a stratum) problems taking turns; seeded."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str], dict[tuple[str, str], list[Candidate]]] = {}
    for c in candidates:
        strata.setdefault(c.stratum, {}).setdefault((c.task, c.prompt_id), []).append(c)
    queues: dict[tuple[str, str], list[Candidate]] = {}
    for s in sorted(strata):
        problems = [strata[s][k] for k in sorted(strata[s])]
        rng.shuffle(problems)
        for pairs in problems:
            rng.shuffle(pairs)
        queues[s] = [p for row in itertools.zip_longest(*problems) for p in row if p is not None]
    order = sorted(queues)
    rng.shuffle(order)
    picked: list[Candidate] = []
    while len(picked) < n and any(queues.values()):
        for s in order:
            if queues[s] and len(picked) < n:
                picked.append(queues[s].pop(0))
    rng.shuffle(picked)
    return picked


def write_annotation_set(
    pairs: Sequence[Candidate],
    problems: Mapping[tuple[str, str, str], str],
    out_dir: Path,
    seed: int,
    n_annotators: int = 2,
) -> list[Path]:
    """annotator_<i>.csv (blank labels, no stage) for each annotator, and key.csv (hidden)."""
    rng = random.Random(seed + 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    width = max(3, len(str(len(pairs))))
    rows, key = [], []
    for i, c in enumerate(pairs, start=1):
        pair_id = f"P{i:0{width}d}"
        swap = rng.random() < 0.5
        a, b = (c.sol_b, c.sol_a) if swap else (c.sol_a, c.sol_b)
        problem = problems[(c.task, c.split, c.prompt_id)]
        rows.append({"pair_id": pair_id, "problem": problem, "sol_a": a, "sol_b": b,
                     "same_strategy": "", "notes": ""})  # fmt: skip
        d = asdict(c)
        d.update(sol_a=a, sol_b=b, sample_a=c.sample_b if swap else c.sample_a,
                 sample_b=c.sample_a if swap else c.sample_b)  # fmt: skip
        key.append({"pair_id": pair_id, **d})
    paths = []
    for i in range(1, n_annotators + 1):
        paths.append(_write_csv(out_dir / f"annotator_{i}.csv", ANNOTATOR_COLUMNS, rows))
    paths.append(_write_csv(out_dir / "key.csv", list(key[0]) if key else ["pair_id"], key))
    return paths


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping]) -> Path:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    return path


# --- scoring -----------------------------------------------------------------------------------


def parse_label(value: str | None) -> bool | None:
    v = (value or "").strip().lower()
    if v in {"y", "yes", "same", "1", "true"}:
        return True
    if v in {"n", "no", "different", "0", "false"}:
        return False
    if v == "":
        return None
    raise ValueError(f"same_strategy must be Y or N, got {value!r}")


def read_labels(path: Path) -> dict[str, bool | None]:
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["pair_id"]: parse_label(row.get("same_strategy")) for row in csv.DictReader(fh)}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """Cohen's kappa of two binary label sequences; None if undefined (chance agreement 1)."""
    if len(a) != len(b):
        raise ValueError("label sequences differ in length")
    n = len(a)
    if n == 0:
        return None
    p_o = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    p_e = pa * pb + (1 - pa) * (1 - pb)
    return None if p_e >= 1.0 else (p_o - p_e) / (1.0 - p_e)


def majority(labels: Sequence[Mapping[str, bool | None]]) -> tuple[dict[str, bool], int]:
    """Pair -> label a strict majority of all annotators gave, and the number of labeled pairs
    without one (two annotators: a disagreement, or a pair only one of them labeled)."""
    out: dict[str, bool] = {}
    no_majority = 0
    for pid in labels[0]:
        votes = [lab[pid] for lab in labels if lab.get(pid) is not None]
        if not votes:
            continue
        yes = sum(bool(v) for v in votes)
        if 2 * yes > len(labels):
            out[pid] = True
        elif 2 * (len(votes) - yes) > len(labels):
            out[pid] = False
        else:
            no_majority += 1
    return out, no_majority


@dataclass(frozen=True)
class Agreement:
    n: int
    accuracy: float | None
    kappa: float | None
    both_same: int  # automatic and human say "same"
    auto_same_human_diff: int
    auto_diff_human_same: int
    both_diff: int


def agreement(pred: Mapping[str, bool], gold: Mapping[str, bool]) -> Agreement:
    ids = [i for i in gold if i in pred]
    p, g = [pred[i] for i in ids], [gold[i] for i in ids]
    pairs = list(zip(p, g, strict=True))
    return Agreement(
        n=len(ids),
        accuracy=sum(x == y for x, y in pairs) / len(ids) if ids else None,
        kappa=cohen_kappa(p, g),
        both_same=sum(x and y for x, y in pairs),
        auto_same_human_diff=sum(x and not y for x, y in pairs),
        auto_diff_human_same=sum(not x and y for x, y in pairs),
        both_diff=sum(not x and not y for x, y in pairs),
    )


def threshold_sweep(
    distances: Mapping[str, float], gold: Mapping[str, bool], thresholds: Sequence[float]
) -> list[tuple[float, Agreement]]:
    """Agreement of "same iff cosine distance <= t" with the majority, for each t."""
    return [(t, agreement({i: d <= t for i, d in distances.items()}, gold)) for t in thresholds]


@dataclass(frozen=True)
class AutoJudgment:
    """What the automatic metrics say about one annotated pair."""

    ast_same: bool | None  # code only: identical normalized syntax trees
    distance: float  # cosine distance of the two strategy-view embeddings
    embedding_same: bool  # distance <= the configured clustering threshold


def strategy_texts(row: Mapping[str, str], domain: str) -> tuple[str, str]:
    """The two texts the strategy embeddings see (homog.metrics.prompt_metrics)."""
    from homog.metrics.code_strategy import normalized_source
    from homog.metrics.math_strategy import strip_final_answer

    if domain == "code":

        def view(src: str) -> str:
            try:
                return normalized_source(src)
            except SyntaxError:
                return src

        return view(row["sol_a"]), view(row["sol_b"])
    return strip_final_answer(row["sol_a"]), strip_final_answer(row["sol_b"])


def auto_judgments(
    key_rows: Sequence[Mapping[str, str]],
    embed: Callable[[Sequence[str]], np.ndarray],
    threshold: float,
) -> dict[str, AutoJudgment]:
    """Automatic judgments of every pair in the key; `embed` returns L2-normalized rows."""
    from homog.metrics.code_strategy import strategy_hash

    texts = [t for r in key_rows for t in strategy_texts(r, r["domain"])]
    emb = embed(texts) if texts else np.zeros((0, 0))
    out = {}
    for i, r in enumerate(key_rows):
        a, b = emb[2 * i], emb[2 * i + 1]
        distance = float(1.0 - np.clip(a @ b, -1.0, 1.0))
        ast_same = None
        if r["domain"] == "code":
            try:
                ast_same = strategy_hash(r["sol_a"]) == strategy_hash(r["sol_b"])
            except SyntaxError:
                ast_same = False
        out[r["pair_id"]] = AutoJudgment(ast_same, distance, distance <= threshold)
    return out


GUIDELINES = {
    "code": """\
# Annotating pairs of code solutions: same strategy?

Each row of your CSV has a problem and two correct solutions to it (`sol_a`, `sol_b`; both pass
the tests). Fill `same_strategy` with Y or N, and use `notes` for anything unclear. Work alone;
do not discuss pairs with the other annotator until both of you have finished.

**Y (same strategy)** when the two solve the problem with the same algorithm and the same
overall structure, so one could be turned into the other by edits that do not change the idea:
renaming, reformatting, comments or docstrings, type hints, different constant values that play
the same role, reordering independent statements, or swapping equivalent constructs (a `for`
loop and a `while` loop over the same sequence; a comprehension and a loop that builds the same
list; an `if`/`else` and a conditional expression; a helper function inlined or not).

**N (different strategy)** when the idea differs: a different algorithm (recursion vs
iteration, a closed-form formula vs a loop, sorting vs a single pass, brute force vs a smarter
method), a different central data structure (set vs list scan, dictionary counting vs
`str.count`), a library call doing the core work vs doing it by hand (`sorted` vs a hand-written
sort, a regex vs manual parsing), or a different decomposition of the problem.

If a pair is borderline, decide by asking: would a teacher describe the two as "the same
approach"? Give your answer and explain in `notes`.
""",
    "math": """\
# Annotating pairs of math solutions: same strategy?

Each row of your CSV has a problem and two correct solutions to it (`sol_a`, `sol_b`; both reach
the right answer). Fill `same_strategy` with Y or N, and use `notes` for anything unclear. Work
alone; do not discuss pairs with the other annotator until both of you have finished.

**Y (same strategy)** when both use the same method in the same order of main steps, even if
the wording, notation, level of detail, or arithmetic shortcuts differ.

**N (different strategy)** when the method differs: e.g. algebra vs a geometric argument,
complementary counting vs direct counting, substitution vs elimination, a formula vs listing
cases, or the same tools applied in a different decomposition of the problem.

If a pair is borderline, decide by asking: would a teacher describe the two as "the same
approach"? Give your answer and explain in `notes`.
""",
}
