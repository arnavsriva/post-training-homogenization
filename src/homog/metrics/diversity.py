"""Per-prompt diversity metrics: pure functions over the k samples of one prompt (D-046).

Each returns one scalar, or None when the metric is undefined for the input (too few samples,
no tokens). Embeddings are L2-normalized rows (homog.metrics.embed). Direction: for Vendi,
cosine distance, distinct-n, POS distinct-n, class and cluster counts, higher means more
diverse; for Self-BLEU and the compression ratios, higher means less diverse.
"""

from __future__ import annotations

import gzip
import re
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

_TOKEN = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> list[str]:
    """Words and single punctuation marks, case kept. One tokenizer for every lexical metric,
    so they are comparable (Texygen's nltk.word_tokenize needs a downloaded sentence model)."""
    return _TOKEN.findall(text)


# --- semantic ---------------------------------------------------------------------------------


def _check_unit_rows(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError("embeddings must be a (k, d) array")
    return emb


def cosine_similarity_matrix(emb: np.ndarray) -> np.ndarray:
    emb = _check_unit_rows(emb)
    return np.clip(emb @ emb.T, -1.0, 1.0)


def vendi_score(emb: np.ndarray) -> float | None:
    """Vendi score with the cosine-similarity kernel: exp of the Shannon entropy of the
    eigenvalues of K/k. 1 when all samples are identical, k when they are orthogonal.

    Source: Friedman & Dieng (2023), "The Vendi Score: A Diversity Evaluation Metric for Machine
    Learning", TMLR (arXiv 2210.02410).
    """
    emb = _check_unit_rows(emb)
    k = emb.shape[0]
    if k == 0:
        return None
    eig = np.linalg.eigvalsh(cosine_similarity_matrix(emb) / k)
    eig = eig[eig > 1e-12]
    return float(np.exp(-np.sum(eig * np.log(eig))))


def mean_pairwise_cosine_distance(emb: np.ndarray) -> float | None:
    """Mean of 1 - cos over all pairs of samples. A similarity measure turned into a diversity
    measure by averaging over pairs, the reduction of Tevet & Berant (2021, §5), "Evaluating the
    Evaluation of Diversity in Natural Language Generation", EACL (arXiv 2004.02990)."""
    emb = _check_unit_rows(emb)
    k = emb.shape[0]
    if k < 2:
        return None
    sim = cosine_similarity_matrix(emb)
    upper = sim[np.triu_indices(k, 1)]
    return float(np.mean(1.0 - upper))


# --- lexical and template ---------------------------------------------------------------------


def _ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n_tokens(token_lists: Sequence[Sequence[str]], n: int) -> float | None:
    """Distinct n-grams over all samples (n-grams never cross a sample boundary) divided by the
    total number of tokens, as Li et al. define it ("the number of distinct unigrams and bigrams
    divided by total number of generated words"; their Table 2).

    Source: Li et al. (2016), "A Diversity-Promoting Objective Function for Neural Conversation
    Models", NAACL (arXiv 1510.03055).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    total = sum(len(t) for t in token_lists)
    if total == 0:
        return None
    distinct = {g for t in token_lists for g in _ngrams(t, n)}
    return len(distinct) / total


def distinct_n(texts: Sequence[str], n: int) -> float | None:
    """distinct-n (Li et al. 2016) of texts, tokenized by `tokenize`."""
    return distinct_n_tokens([tokenize(t) for t in texts], n)


def self_bleu(texts: Sequence[str], max_n: int = 4) -> float | None:
    """Mean BLEU of each sample against all the others as references: NLTK's sentence_bleu with
    uniform weights up to `max_n`-grams and smoothing method1, exactly as Texygen computes it
    (utils/metrics/SelfBleu.py), but with `tokenize` instead of nltk.word_tokenize. Empty samples
    are skipped; None with fewer than two non-empty samples. Higher means less diverse.

    Source: Zhu et al. (2018), "Texygen: A Benchmarking Platform for Text Generation Models",
    SIGIR (arXiv 1802.01886).
    """
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    tokens = [t for t in (tokenize(x) for x in texts) if t]
    if len(tokens) < 2:
        return None
    weights = tuple(1.0 / max_n for _ in range(max_n))
    smooth = SmoothingFunction().method1
    scores = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # NLTK warns on zero n-gram overlaps
        for i, hyp in enumerate(tokens):
            refs = tokens[:i] + tokens[i + 1 :]
            scores.append(sentence_bleu(refs, hyp, weights, smoothing_function=smooth))
    return float(np.mean(scores))


def compression_ratio(texts: Sequence[str]) -> float | None:
    """Size of the samples joined by spaces over its gzip size (level 9, fixed header time).
    Higher means more repetition, i.e. less diverse.

    Source: Shaib et al. (2024), "Standardizing the Measurement of Text Diversity: A Tool and a
    Comparative Analysis of Scores", AACL 2025 (arXiv 2403.00553), eq. 4. Their package
    (`diversity.compression_ratio`) writes the gzip output through a second GzipFile, which adds
    a few dozen bytes; we compress once, so our ratios are slightly higher than the package's.
    """
    data = " ".join(texts).encode("utf-8")
    if not data:
        return None
    return len(data) / len(gzip.compress(data, compresslevel=9, mtime=0))


def pos_compression_ratio(tag_lists: Sequence[Sequence[str]]) -> float | None:
    """Compression ratio of the Penn Treebank tag sequences (CR-POS). Higher means more
    repeated syntax.

    Sources: Shaib et al. (2024), arXiv 2403.00553 ("Part-of-Speech Compression Ratio"), and
    Shaib, Elazar, Li & Wallace (2024), "Detection and Measurement of Syntactic Templates in
    Generated Text", EMNLP (arXiv 2407.00211), which tag with spaCy's tagger as we do.
    """
    return compression_ratio([" ".join(tags) for tags in tag_lists])


def pos_distinct_n(tag_lists: Sequence[Sequence[str]], n: int = 6) -> float | None:
    """distinct-n (Li et al. 2016) over Penn Treebank tag sequences: few distinct POS n-grams
    means repeated syntactic templates. n = 6 is the template length Shaib et al. (2024b, EMNLP,
    arXiv 2407.00211) report; their template rate is defined over a whole corpus, so for a
    per-prompt scalar we use the distinct ratio of their template-length POS n-grams."""
    return distinct_n_tokens(tag_lists, n)


# --- clusters, classes and counts --------------------------------------------------------------


def agglomerative_labels(emb: np.ndarray, threshold: float) -> list[int]:
    """Average-linkage agglomerative clustering on cosine distance: repeatedly merge the two
    clusters with the smallest mean pairwise distance while it is at most `threshold`. Ties go to
    the earliest pair. Labels are numbered by first member. Deterministic, O(k^3); k <= 64 here.
    """
    emb = _check_unit_rows(emb)
    k = emb.shape[0]
    if k == 0:
        return []
    dist = np.clip(1.0 - cosine_similarity_matrix(emb), 0.0, 2.0)
    clusters: list[list[int]] = [[i] for i in range(k)]
    while len(clusters) > 1:
        best: tuple[float, int, int] | None = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                d = float(dist[np.ix_(clusters[a], clusters[b])].mean())
                if best is None or d < best[0] - 1e-12:
                    best = (d, a, b)
        assert best is not None
        if best[0] > threshold:
            break
        _, a, b = best
        clusters[a] = sorted(clusters[a] + clusters[b])
        del clusters[b]
    labels = [0] * k
    for label, members in enumerate(sorted(clusters, key=min)):
        for i in members:
            labels[i] = label
    return labels


def canonical_labels(keys: Sequence[object]) -> list[int]:
    """Group equal keys (e.g. strategy hashes): labels numbered by first appearance."""
    seen: dict[object, int] = {}
    return [seen.setdefault(key, len(seen)) for key in keys]


def greedy_partition(n: int, matches: Callable[[int, list[int]], list[bool]]) -> list[int]:
    """NoveltyBench v1.0's partition: item i joins the class of the first class head it matches
    (`matches(i, heads)` says, per head, whether head and item are equivalent), else it starts a
    new class with itself as head. Items are visited in order 0..n-1.

    Source: Zhang et al. (2025), "NoveltyBench: Evaluating Language Models for Humanlike
    Diversity" (arXiv 2504.05228); `partition_pairwise` in src/partition.py of
    github.com/novelty-bench/novelty-bench at commit 64a23be6b18e.
    """
    heads: list[int] = []
    labels = [-1] * n
    for i in range(n):
        if heads:
            verdicts = matches(i, list(heads))
            if len(verdicts) != len(heads):
                raise ValueError("one verdict per head expected")
            hit = next((c for c, ok in enumerate(verdicts) if ok), None)
            if hit is not None:
                labels[i] = hit
                continue
        labels[i] = len(heads)
        heads.append(i)
    return labels


@dataclass(frozen=True)
class CountSummary:
    """Distinct groups among c items (strategies among correct samples, classes, clusters)."""

    n_items: int
    n_distinct: int
    ratio: float | None  # n_distinct / c; None if c < 2
    pair_diff: float | None  # P(two distinct items differ); None if c < 2

    @classmethod
    def of(cls, labels: Sequence[int]) -> CountSummary:
        """`pair_diff` is the unbiased Gini-Simpson index, 1 - sum_j m_j (m_j - 1) / (c (c - 1)):
        the probability that two of the c items drawn without replacement are in different groups.
        Unlike n_distinct / c it does not shrink as c grows, so it compares checkpoints whose
        accuracy (and so c) differs. With c < 2 neither ratio is defined."""
        c = len(labels)
        sizes = Counter(labels).values()
        distinct = len(sizes)
        if c < 2:
            return cls(c, distinct, None, None)
        same = sum(m * (m - 1) for m in sizes) / (c * (c - 1))
        return cls(c, distinct, distinct / c, 1.0 - same)
