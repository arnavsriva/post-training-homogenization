"""The real metric models at their pinned revisions (D-047, D-048): run with `-m network`.

Downloads about 2.5 GB on first use (UniXcoder, GTE-ModernBERT, the NoveltyBench DeBERTa
classifier and its tokenizer), then runs on CPU from the Hub cache.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from homog.metrics.code_strategy import normalized_source
from homog.metrics.config import load_metrics_settings
from homog.metrics.diversity import agglomerative_labels
from homog.metrics.embed import HFEmbedder
from homog.metrics.partition import NoveltyBenchClassifier, partition_responses
from test_diversity_metrics import (
    BUILTIN,
    CLOSED_FORM,
    HELPER,
    LOOP,
    LOOP_OTHER_LITERALS,
    LOOP_RENAMED,
    RECURSION,
)

pytestmark = pytest.mark.network

SETTINGS = load_metrics_settings(Path(__file__).resolve().parents[1] / "configs" / "metrics.yaml")
HAIKU = "Here's a haiku:\n\nAutumn moonlight—\na worm digs silently\ninto the chestnut."
HAIKU_2 = "Autumn moon shines;\nthe worm digs quietly\ninto a chestnut."


def test_code_embeddings_merge_renamed_copies_and_split_algorithms() -> None:
    emb = HFEmbedder(SETTINGS.embedders["code"]).embed(
        [normalized_source(s) for s in
         (LOOP, LOOP_RENAMED, LOOP_OTHER_LITERALS, RECURSION, CLOSED_FORM, BUILTIN, HELPER)]
    )  # fmt: skip
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    threshold = SETTINGS.strategy.code_cluster_threshold
    assert agglomerative_labels(emb, threshold) == [0, 0, 0, 1, 2, 3, 4]


def test_text_embeddings_rank_a_paraphrase_above_an_unrelated_sentence() -> None:
    emb = HFEmbedder(SETTINGS.embedders["text"]).embed(
        ["The cat sat on the mat.", "A cat was sitting on the mat.", "Stock markets fell."]
    )
    d = 1.0 - emb @ emb.T
    assert d[0, 1] < 0.1 < d[0, 2]


def test_classifier_reproduces_noveltybench_inputs_and_scores() -> None:
    import sentencepiece as spm
    import torch
    from huggingface_hub import hf_hub_download

    spec = SETTINGS.partition
    clf = NoveltyBenchClassifier(spec)
    pairs = [
        (HAIKU, HAIKU_2),
        (HAIKU, "  multiple   spaces\tand tabs, émojis 🎉 and naïve café"),
        ("The cat sat on the mat.", "A cat was sitting on the mat."),
    ]
    batched = clf.scores(pairs)
    tok, model = clf._tokenizer, clf._model
    sp = spm.SentencePieceProcessor(
        model_file=hf_hub_download(spec.tokenizer_repo_id, "spm.model",
                                   revision=spec.tokenizer_revision)
    )  # fmt: skip
    for (a, b), score in zip(pairs, batched, strict=True):
        assert tok.encode(a, add_special_tokens=False) == sp.encode(a)
        ids, types = clf._encode(a, b)
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids]), token_type_ids=torch.tensor([types]))
        assert score == pytest.approx(logits.logits.softmax(-1)[0, 1].item(), abs=1e-5)
    assert batched[0] > spec.threshold > batched[1]
    assert partition_responses([HAIKU, HAIKU, HAIKU_2], clf) == [0, 0, 0]
