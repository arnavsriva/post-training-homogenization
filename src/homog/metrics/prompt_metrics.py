"""All diversity metrics of one prompt's k samples (D-046 to D-050).

What each metric family sees (configs/metrics.yaml `tasks`):
  - semantic (Vendi, mean cosine distance), every task: the "semantic view" of every sample.
    For code it is the verifier's extracted program, normalized (homog.metrics.code_strategy):
    without comments, docstrings, imports and annotations, identifiers alpha-renamed and
    literals canonicalized, so the code embedder compares structure rather than naming
    (OBSERVATIONS 2026-12-18). Samples without a program (extraction failures, truncated with
    nothing gradable) are left out. For math and NoveltyBench it is the graded response (cut at
    a stop string for base few-shot, D-045). Truncated samples are kept (D-045: never dropped).
  - lexical and template (distinct-n, Self-BLEU, compression ratios, POS distinct-n) and the
    NoveltyBench partition: the graded responses of the open-ended task.
  - Samples with no answer (a blank graded answer: cut off inside the reasoning, D-070/D-078, or
    finished blank) are left out of every answer-level view, as code leaves out samples without
    a program (D-079, the author's Q-016 decision); `n_no_answer` records how many. A response
    view needs >= 2 answers, else its metrics are None. The whole-output view (`full_*`,
    `token_entropy`) keeps every sample.
  - strategy, code and math: the correct samples only (verdict status `pass`; prompts whose
    reference solution failed on the verifying machine are left out, as in pass@k). Code
    counts distinct normalized syntax trees and average-linkage clusters of the normalized
    programs' embeddings; math clusters embeddings of the reasoning with the final answer
    removed (homog.metrics.math_strategy).
    A prompt needs c >= 2 correct samples: with c = 0 there is nothing to count, and with c = 1
    any count is trivially 1, which would make a checkpoint that solves few prompts look
    diverse. Such prompts get None for every strategy metric (their c is still recorded).

Each prompt also records the mean length (characters) of the texts each family saw, the
covariate of the length control (homog.analysis.diversity_summary, D-051).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from homog.metrics.code_strategy import normalized_source, strategy_hash
from homog.metrics.config import MetricsSettings, TaskMetrics
from homog.metrics.diversity import (
    CountSummary,
    agglomerative_labels,
    canonical_labels,
    compression_ratio,
    distinct_n,
    mean_pairwise_cosine_distance,
    pos_compression_ratio,
    pos_distinct_n,
    self_bleu,
    vendi_score,
)
from homog.metrics.math_strategy import strip_final_answer

Direction = Literal["higher", "lower"]  # which way is more diverse
Covariate = Literal["len_all", "len_correct"]


@dataclass(frozen=True)
class MetricInfo:
    name: str
    direction: Direction
    covariate: Covariate
    family: str


def metric_catalog(settings: MetricsSettings) -> dict[str, MetricInfo]:
    """Every metric a record can hold, with its direction and length covariate."""
    lex = settings.lexical
    entries = [
        MetricInfo("vendi", "higher", "len_all", "semantic"),
        MetricInfo("cosine_distance", "higher", "len_all", "semantic"),
        *(MetricInfo(f"distinct_{n}", "higher", "len_all", "lexical") for n in lex.distinct_n),
        MetricInfo("self_bleu", "lower", "len_all", "lexical"),
        MetricInfo("compression_ratio", "lower", "len_all", "lexical"),
        MetricInfo("pos_compression_ratio", "lower", "len_all", "template"),
        MetricInfo(f"pos_distinct_{lex.pos_ngram_n}", "higher", "len_all", "template"),
        MetricInfo("distinct_classes", "higher", "len_all", "partition"),
        # Mean token entropy over the whole output, reasoning included (D-038, D-070).
        MetricInfo("token_entropy", "higher", "len_full", "entropy"),
        # Appendix view: the whole output, reasoning included (D-070).
        *(
            MetricInfo(f"full_distinct_{n}", "higher", "len_full", "full_output")
            for n in settings.full_output.distinct_n
        ),
        MetricInfo("full_compression_ratio", "lower", "len_full", "full_output"),
    ]
    for prefix in ("ast", "cluster"):
        entries += [
            MetricInfo(f"{prefix}_distinct", "higher", "len_correct", "strategy"),
            MetricInfo(f"{prefix}_distinct_ratio", "higher", "len_correct", "strategy"),
            MetricInfo(f"{prefix}_pair_diff", "higher", "len_correct", "strategy"),
        ]
    return {e.name: e for e in entries}


@dataclass(frozen=True)
class Sample:
    """One graded sample, with its verdict for code and math."""

    sample_idx: int
    text: str  # as graded (D-045): for the reasoning formats, the answer after the block
    n_tokens: int
    truncated: bool
    status: str | None = None  # verdict status; None for the open-ended task
    program: str | None = None  # the verifier's extracted program (code)
    reference_ok: bool | None = None
    # The whole output, reasoning block included (D-070); None: same as `text`.
    full_text: str | None = None
    entropy_mean: float | None = None  # mean token entropy over the whole output (D-038)

    @property
    def whole(self) -> str:
        return self.text if self.full_text is None else self.full_text


def _mean_len(texts: Sequence[str]) -> float | None:
    return float(np.mean([len(t) for t in texts])) if texts else None


def program_view(sample: Sample) -> str | None:
    if not sample.program:
        return None
    try:
        return normalized_source(sample.program)
    except SyntaxError:  # cannot happen for the verifier's parseable span, but be safe
        return None


MIN_ANSWERS = 2  # a response view with fewer answers has no diversity to measure (D-079)


def answered(samples: Sequence[Sample]) -> list[Sample]:
    """Samples whose graded answer is not blank (D-079)."""
    return [s for s in samples if s.text.strip()]


def semantic_view(samples: Sequence[Sample], task: TaskMetrics) -> list[tuple[int, str]]:
    """(sample_idx, text) of the samples the semantic metrics see."""
    if task.view == "response":
        return [(s.sample_idx, s.text) for s in answered(samples)]
    return [(s.sample_idx, t) for s in samples if (t := program_view(s)) is not None]


def correct_samples(samples: Sequence[Sample], include_truncated: bool) -> list[Sample] | None:
    """Passing samples; None if the prompt's reference failed on the verifying machine."""
    if any(s.reference_ok is False for s in samples):
        return None
    return [s for s in samples if s.status == "pass" and (include_truncated or not s.truncated)]


def strategy_view(correct: Sequence[Sample], task: TaskMetrics) -> list[tuple[int, str]]:
    if task.strategy == "code":
        return [(s.sample_idx, t) for s in correct if (t := program_view(s)) is not None]
    return [(s.sample_idx, strip_final_answer(s.text)) for s in correct]


VectorLookup = Callable[[str, Sequence[str]], np.ndarray]  # (embedding view name, texts)
TagLookup = Callable[[Sequence[str]], list[list[str]]]
Partitioner = Callable[[Sequence[str]], list[int]]


def embedding_views(task: TaskMetrics) -> tuple[str, str | None]:
    """Cache names of the semantic and strategy embedding views of a task."""
    if task.view == "program":
        return "program", ("program" if task.strategy == "code" else None)
    return "response", ("reasoning" if task.strategy == "math" else None)


def _strategy(
    prefix: str, labels: list[int] | None, out: dict[str, Any], keep: dict[str, list[int]]
) -> None:
    if labels is None:
        out.update({f"{prefix}_distinct": None, f"{prefix}_distinct_ratio": None,
                    f"{prefix}_pair_diff": None})  # fmt: skip
        return
    s = CountSummary.of(labels)
    out[f"{prefix}_distinct"] = s.n_distinct
    out[f"{prefix}_distinct_ratio"] = s.ratio
    out[f"{prefix}_pair_diff"] = s.pair_diff
    keep[prefix] = labels


def prompt_metrics(
    samples: Sequence[Sample],
    task: TaskMetrics,
    settings: MetricsSettings,
    vectors: VectorLookup,
    tags: TagLookup | None = None,
    partition: Partitioner | None = None,
) -> dict[str, Any]:
    """Metric values, lengths, counts and labels of one prompt (samples in sample_idx order)."""
    samples = sorted(samples, key=lambda s: s.sample_idx)
    sem_view, strat_view = embedding_views(task)
    metrics: dict[str, Any] = {}
    labels: dict[str, list[int]] = {}

    sem = semantic_view(samples, task)
    if sem and (task.view != "response" or len(sem) >= MIN_ANSWERS):
        emb = vectors(sem_view, [t for _, t in sem])
        metrics["vendi"] = vendi_score(emb)
        metrics["cosine_distance"] = mean_pairwise_cosine_distance(emb)
    else:
        metrics["vendi"] = metrics["cosine_distance"] = None

    answers = answered(samples)
    texts = [s.text for s in answers]
    enough_answers = len(texts) >= MIN_ANSWERS
    if task.lexical:
        lex = settings.lexical
        names = [*(f"distinct_{n}" for n in lex.distinct_n), "self_bleu", "compression_ratio",
                 "pos_compression_ratio", f"pos_distinct_{lex.pos_ngram_n}"]  # fmt: skip
        if not enough_answers:
            metrics.update(dict.fromkeys(names))
        else:
            for n in lex.distinct_n:
                metrics[f"distinct_{n}"] = distinct_n(texts, n)
            metrics["self_bleu"] = self_bleu(texts, lex.self_bleu_max_n)
            metrics["compression_ratio"] = compression_ratio(texts)
            if tags is None:
                raise ValueError("lexical metrics need a tagger")
            tag_lists = tags(texts)
            metrics["pos_compression_ratio"] = pos_compression_ratio(tag_lists)
            metrics[f"pos_distinct_{lex.pos_ngram_n}"] = pos_distinct_n(tag_lists, lex.pos_ngram_n)
    if task.partition:
        if partition is None:
            raise ValueError("the partition metric needs a classifier")
        if enough_answers:
            labels["partition"] = partition(texts)  # aligned with `answered_idx`
            metrics["distinct_classes"] = len(set(labels["partition"]))
        else:
            metrics["distinct_classes"] = None

    whole = [s.whole for s in samples]
    ents = [s.entropy_mean for s in samples if s.entropy_mean is not None]
    metrics["token_entropy"] = float(np.mean(ents)) if ents else None
    if settings.full_output.enabled:
        for n in settings.full_output.distinct_n:
            metrics[f"full_distinct_{n}"] = distinct_n(whole, n)
        metrics["full_compression_ratio"] = compression_ratio(whole)

    correct: list[Sample] | None = None
    strat: list[tuple[int, str]] = []
    if task.strategy is not None:
        correct = correct_samples(samples, settings.strategy.include_truncated)
        strat = strategy_view(correct, task) if correct is not None else []
        enough = correct is not None and len(strat) >= 2
        if task.strategy == "code":
            hashes = [strategy_hash(t) for _, t in strat] if enough else None
            _strategy("ast", canonical_labels(hashes) if hashes else None, metrics, labels)
        cluster_labels = None
        if enough and strat_view is not None:
            emb = vectors(strat_view, [t for _, t in strat])
            threshold = (
                settings.strategy.code_cluster_threshold
                if task.strategy == "code"
                else settings.strategy.math_cluster_threshold
            )
            cluster_labels = agglomerative_labels(emb, threshold)
        _strategy("cluster", cluster_labels, metrics, labels)

    return {
        "n_samples": len(samples),
        "n_truncated": sum(s.truncated for s in samples),
        "n_no_answer": len(samples) - len(answers),  # left out of the answer-level views (D-079)
        "answered_idx": [s.sample_idx for s in answers],
        "mean_tokens": float(np.mean([s.n_tokens for s in samples])) if samples else None,
        "semantic_idx": [i for i, _ in sem],
        "correct_idx": [i for i, _ in strat],
        "n_correct": None if correct is None else len(correct),
        "len_all": _mean_len([t for _, t in sem]) if not task.lexical else _mean_len(texts),
        "len_correct": _mean_len([t for _, t in strat]),
        "len_full": _mean_len(whole),
        "n_with_reasoning": sum(s.full_text is not None for s in samples),
        "metrics": metrics,
        "labels": labels,
    }
