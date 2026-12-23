"""The diversity-metric stage: generation (+ verdict) shards in, metric shards out (D-052).

Layout: every generation unit `<root>/<run>/<model>/<task>/<decoder>/` gets a metric unit at
the same relative path under `<root>/metrics/`; `shard_NNNN.jsonl` holds one record per prompt
of generation shard NNNN, with its own `manifest.json`. Embeddings are cached under
`<root>/embeddings/<embedder>/` (homog.metrics.embed), so on Colab both live on Drive.

Resume follows verification (D-043): atomic writes, a shard is done only when the manifest lists
it with its prompt ids and file sizes, and finished shards are skipped. A metric shard records
the sha256 of the generation shard and, for code and math, of the verdict shard it used; if
either is rewritten, the shard is redone. A code or math shard whose verdicts are missing or
stale waits (it is counted, not computed). The unit fingerprint holds the metric settings for
its task, the embedder and classifier revisions, the normalizer versions, the grading policy
and the generation and verdict fingerprints; a different one is refused unless --recompute
deletes the unit's metric shards first (cached embeddings stay).
"""

from __future__ import annotations

import json
import logging
import platform
import shutil
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from homog.generate.config import METRICS_DIR
from homog.generate.shards import (
    MANIFEST,
    open_unit,
    read_jsonl,
    remove_stale_tmp,
    shard_is_complete,
    shard_paths,
    write_shard,
)
from homog.metrics.code_strategy import STRATEGY_NORMALIZER
from homog.metrics.config import MetricsSettings, TaskMetrics
from homog.metrics.embed import Embedder, EmbeddingCache
from homog.metrics.math_strategy import MATH_STRATEGY_VIEW
from homog.metrics.partition import PairScorer, partition_responses
from homog.metrics.pos import Tagger
from homog.metrics.prompt_metrics import (
    Sample,
    correct_samples,
    embedding_views,
    prompt_metrics,
    semantic_view,
    strategy_view,
)
from homog.models.registry import REASONING_FORMATS, DatasetRegistry
from homog.verify.stage import VERDICTS_DIR, VERIFIER_OF_TASK, GenUnit, discover_units, task_split
from homog.verify.truncation import GRADING_POLICY, graded_record

log = logging.getLogger("homog.metrics")

METRICS_VERSION = "metrics-3"  # bump when a metric's definition changes (2: D-070; 3: D-079)


def metric_dir(root: Path, unit: GenUnit) -> Path:
    return root / METRICS_DIR / unit.rel


@dataclass(frozen=True)
class MetricsOptions:
    limit: int | None = None  # first N prompts of each unit (pilots)
    recompute: bool = False  # delete a unit's metric shards made with other settings
    dry_run: bool = False

    def __post_init__(self) -> None:
        if self.limit is not None and self.limit <= 0:
            raise ValueError("limit must be positive")


@dataclass
class UnitResult:
    unit: str
    n_shards: int = 0  # generation shards in scope
    n_new: int = 0  # metric shards written now (or pending, in a dry run)
    n_waiting: int = 0  # code/math shards whose verdicts are missing or stale
    n_prompts: int = 0  # metric records written now
    wall_s: float = 0.0


class Resources:
    """The models a run needs, created on first use (factories are injectable for tests)."""

    def __init__(
        self,
        root: Path,
        settings: MetricsSettings,
        make_embedder: Callable[[str], Embedder],
        make_tagger: Callable[[], Tagger],
        make_scorer: Callable[[], PairScorer],
    ) -> None:
        self.root = root
        self.settings = settings
        self._make_embedder = make_embedder
        self._make_tagger = make_tagger
        self._make_scorer = make_scorer
        self._caches: dict[str, EmbeddingCache] = {}
        self._tagger: Tagger | None = None
        self._scorer: PairScorer | None = None

    def cache(self, kind: str) -> EmbeddingCache:
        if kind not in self._caches:
            self._caches[kind] = EmbeddingCache(self.root, self._make_embedder(kind))
        return self._caches[kind]

    @property
    def tagger(self) -> Tagger:
        if self._tagger is None:
            self._tagger = self._make_tagger()
        return self._tagger

    @property
    def scorer(self) -> PairScorer:
        if self._scorer is None:
            self._scorer = self._make_scorer()
        return self._scorer

    def fingerprint(self, task: TaskMetrics) -> dict[str, Any]:
        s = self.settings
        fp: dict[str, Any] = {
            "task": task.model_dump(mode="json"),
            "embedder": self.cache(task.embedder).embedder.fingerprint(),
        }
        if task.lexical:
            lexical = s.lexical.model_dump(mode="json")
            fp["lexical"] = {**lexical, "tagger": self.tagger.fingerprint()}
        if task.partition:
            fp["partition"] = self.scorer.fingerprint()
        fp["full_output"] = s.full_output.model_dump(mode="json")
        if task.strategy == "code":
            fp["strategy"] = {
                "normalizer": STRATEGY_NORMALIZER,
                "cluster_threshold": s.strategy.code_cluster_threshold,
                "include_truncated": s.strategy.include_truncated,
            }
        elif task.strategy == "math":
            fp["strategy"] = {
                "view": MATH_STRATEGY_VIEW,
                "cluster_threshold": s.strategy.math_cluster_threshold,
                "include_truncated": s.strategy.include_truncated,
            }
        return fp


def unit_fingerprint(
    resources: Resources,
    task: TaskMetrics,
    gen_manifest: Mapping[str, Any],
    verdict_manifest: Mapping[str, Any] | None,
    extra_stops: Sequence[str],
) -> dict[str, Any]:
    return {
        "metrics_version": METRICS_VERSION,
        "settings": resources.fingerprint(task),
        "grading": {"policy": GRADING_POLICY, "base_fewshot_extra_stops": list(extra_stops)},
        "generation_fingerprint_hash": gen_manifest["fingerprint_hash"],
        "verdict_fingerprint_hash": None
        if verdict_manifest is None
        else verdict_manifest["fingerprint_hash"],
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _read_manifest(path: Path) -> dict[str, Any] | None:
    p = path / MANIFEST
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def to_samples(
    records: Sequence[Mapping[str, Any]],
    verdicts: Mapping[tuple[str, int], Mapping[str, Any]] | None,
    extra_stops: Sequence[str],
) -> dict[str, list[Sample]]:
    """Graded samples per prompt id, in shard order; with their verdicts for code and math.

    The text is read by the rule its verdict was graded under (`answer_rule`, D-077), so the
    answer-level metrics see the answer the verifier graded; the verdict fingerprint, in this
    unit's, changes with the rule.
    """
    out: dict[str, list[Sample]] = defaultdict(list)
    for r in records:
        v = None if verdicts is None else verdicts[(r["prompt_id"], r["sample_idx"])]
        g = graded_record(r, extra_stops, None if v is None else v.get("answer_rule"))
        reasoning = r["prompt_format"] in REASONING_FORMATS
        out[r["prompt_id"]].append(
            Sample(
                sample_idx=r["sample_idx"],
                text=g["text"],
                n_tokens=r["n_tokens"],
                truncated=g["truncated"],
                status=None if v is None else v["status"],
                program=None if v is None or v["verifier"] != "code" else v["extracted"],
                reference_ok=None if v is None else v["reference_ok"],
                full_text=r["text"] if reasoning else None,
                entropy_mean=(r.get("entropy") or {}).get("mean"),
            )
        )
    return out


def _identity(r: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("experiment", "model_id", "revision", "resolved_sha", "lineage", "stage",
            "stage_kind", "rl_step", "task", "split", "prompt_id", "prompt_format")  # fmt: skip
    return {**{k: r[k] for k in keys}, "decoding": r["decoding"]["name"],
            "decoding_params": r["decoding"]}  # fmt: skip


class _ShardVectors:
    """Embeddings of one shard's texts, fetched per view in one batch through the cache."""

    def __init__(self, cache: EmbeddingCache, rel: Path, index: int) -> None:
        self.cache, self.rel, self.index = cache, rel, index
        self.table: dict[str, dict[str, np.ndarray]] = {}

    def prefetch(self, view: str, texts: Sequence[str]) -> None:
        unique = list(dict.fromkeys(texts))
        if not unique:
            return
        vecs = self.cache.get(self.rel, f"shard_{self.index:04d}.{view}", unique)
        self.table.setdefault(view, {}).update(zip(unique, vecs, strict=True))

    def __call__(self, view: str, texts: Sequence[str]) -> np.ndarray:
        table = self.table[view]
        return np.stack([table[t] for t in texts])


def metrics_unit(
    unit: GenUnit,
    root: Path,
    task_name: str,
    task: TaskMetrics,
    resources: Resources,
    opts: MetricsOptions,
    extra_stops: Sequence[str] = (),
) -> UnitResult:
    start = time.monotonic()
    gen_manifest = json.loads((unit.path / MANIFEST).read_text(encoding="utf-8"))
    has_verdicts = task_name in VERIFIER_OF_TASK
    vdir = root / VERDICTS_DIR / unit.rel
    verdict_manifest = _read_manifest(vdir) if has_verdicts else None
    result = UnitResult(unit.label)
    if has_verdicts and verdict_manifest is None:
        result.n_waiting = len(gen_manifest["shards"])
        log.warning("%s: not verified yet; run python -m homog.verify first", unit.label)
        return result
    out = metric_dir(root, unit)
    if opts.recompute and not opts.dry_run and out.exists():
        log.info("%s: --recompute deletes %s", unit.label, out)
        shutil.rmtree(out)
    fp = unit_fingerprint(resources, task, gen_manifest, verdict_manifest, extra_stops)
    manifest = open_unit(out, fp, create=not opts.dry_run)
    if not opts.dry_run:
        remove_stale_tmp(out)
    ordered = [
        i for k in sorted(gen_manifest["shards"]) for i in gen_manifest["shards"][k]["prompt_ids"]
    ]
    wanted = None if opts.limit is None else set(ordered[: opts.limit])
    sem_view, strat_view = embedding_views(task)
    for key in sorted(gen_manifest["shards"]):
        entry = gen_manifest["shards"][key]
        index = int(key)
        ids = [i for i in entry["prompt_ids"] if wanted is None or i in wanted]
        if not ids or not shard_is_complete(unit.path, gen_manifest, index, entry["prompt_ids"]):
            continue
        result.n_shards += 1
        source: dict[str, Any] = {"generation_jsonl_sha256": entry["jsonl"]["sha256"]}
        if has_verdicts:
            assert verdict_manifest is not None
            ventry = verdict_manifest["shards"].get(key)
            fresh = (
                ventry is not None
                and ventry.get("source", {}).get("generation_jsonl_sha256") == source[
                    "generation_jsonl_sha256"]
                and shard_is_complete(vdir, verdict_manifest, index, ids)
            )  # fmt: skip
            if not fresh:
                result.n_waiting += 1
                continue
            source["verdict_jsonl_sha256"] = ventry["jsonl"]["sha256"]
        done = shard_is_complete(out, manifest, index, ids)
        if done and manifest["shards"][key].get("source") == source:
            continue
        result.n_new += 1
        if opts.dry_run:
            continue
        keep = set(ids)
        gen_rows = read_jsonl(shard_paths(unit.path, index)[0])
        records = [r for r in gen_rows if r["prompt_id"] in keep]
        verdicts = None
        if has_verdicts:
            verdicts = {
                (v["prompt_id"], v["sample_idx"]): v
                for v in read_jsonl(shard_paths(vdir, index)[0])
                if v["prompt_id"] in keep
            }
        by_prompt = to_samples(records, verdicts, extra_stops)
        vectors = _ShardVectors(resources.cache(task.embedder), unit.rel, index)
        sem_texts = [t for s in by_prompt.values() for _, t in semantic_view(s, task)]
        vectors.prefetch(sem_view, sem_texts)
        if strat_view is not None:
            include = resources.settings.strategy.include_truncated
            texts = []
            for s in by_prompt.values():
                correct = correct_samples(s, include)
                if correct is not None and len(correct) >= 2:
                    texts += [t for _, t in strategy_view(correct, task)]
            vectors.prefetch(strat_view, texts)
        first = {}
        for r in records:
            first.setdefault(r["prompt_id"], r)
        rows = []
        for pid in ids:
            body = prompt_metrics(
                by_prompt[pid],
                task,
                resources.settings,
                vectors,
                tags=resources.tagger.tags if task.lexical else None,
                partition=(lambda texts: partition_responses(texts, resources.scorer))
                if task.partition
                else None,
            )
            rows.append({**_identity(first[pid]), **body, "generation_shard": index,
                         "metrics_version": METRICS_VERSION, "created_at": _now()})  # fmt: skip
        provenance = {"platform": f"{platform.system()}-{platform.machine()}"}
        write_shard(out, manifest, index, ids, rows, None, _now(),
                    extra={"source": source, "provenance": provenance})  # fmt: skip
        result.n_prompts += len(rows)
    result.wall_s = time.monotonic() - start
    return result


def metrics_run(
    root: Path,
    run: str,
    datasets: DatasetRegistry,
    resources: Resources,
    opts: MetricsOptions,
    select: Callable[[GenUnit, str], bool] = lambda unit, task: True,
    extra_stops: Callable[[str], Sequence[str]] = lambda task: (),
) -> list[UnitResult]:
    """Metrics for every selected unit of a run whose task has a metric configuration."""
    results = []
    for unit in discover_units(root, run):
        task_name, _ = task_split(unit.task_dir, datasets)
        if not select(unit, task_name):
            continue
        task = resources.settings.tasks.get(task_name)
        if task is None:
            log.info("%s: no metrics configured for %s", unit.label, task_name)
            continue
        r = metrics_unit(unit, root, task_name, task, resources, opts, extra_stops(task_name))
        log.info(
            "%s: %d new of %d shards (%d waiting for verdicts), %d prompts (%.1fs)",
            unit.label, r.n_new, r.n_shards, r.n_waiting, r.n_prompts, r.wall_s,
        )  # fmt: skip
        results.append(r)
    return results
