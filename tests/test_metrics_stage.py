"""The diversity-metric stage, its embedding cache, the length control and the annotation kit
(D-046 to D-053). Offline: fake runs on disk, fake embedders, tagger and classifier."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from homog.analysis.annotation import (
    ANNOTATOR_COLUMNS,
    Candidate,
    agreement,
    auto_judgments,
    cohen_kappa,
    collect_candidates,
    majority,
    parse_label,
    read_labels,
    read_rows,
    stratified_sample,
    threshold_sweep,
    write_annotation_set,
)
from homog.analysis.diversity_summary import (
    estimate,
    load_metric_records,
    metrics_report,
)
from homog.generate.config import RESERVED_RUN_NAMES
from homog.generate.shards import (
    MANIFEST,
    FingerprintMismatchError,
    open_unit,
    write_shard,
)
from homog.generate.usage import USAGE_FILE, read_usage
from homog.metrics.config import AggregateSettings, TaskMetrics, load_metrics_settings
from homog.metrics.embed import EmbeddingCache, _batches, text_hash
from homog.metrics.partition import partition_responses
from homog.metrics.prompt_metrics import Sample, prompt_metrics
from homog.metrics.stage import METRICS_DIR, MetricsOptions, Resources, metrics_run
from homog.models.registry import load_dataset_registry
from homog.verify.stage import VERDICTS_DIR
from test_diversity_metrics import CLOSED_FORM, LOOP, LOOP_RENAMED, RECURSION
from verify_fixtures import gen_record, write_generation_unit

REPO = Path(__file__).resolve().parents[1]
DATASETS = load_dataset_registry(REPO / "configs" / "datasets.yaml")
SETTINGS = load_metrics_settings(REPO / "configs" / "metrics.yaml")
MODEL = "org__model@aaaaaaaaaaaa"
STAMP = "2026-12-01T00:00:00+00:00"


# --- fakes ----------------------------------------------------------------------------------


class FakeEmbedder:
    """Unit vectors seeded by the text: equal texts coincide, different ones are ~orthogonal."""

    def __init__(self, key: str = "fake-embedder") -> None:
        self.key = key
        self.calls: list[list[str]] = []

    def fingerprint(self) -> dict[str, Any]:
        return {"fake": self.key}

    def embed(self, texts):
        self.calls.append(list(texts))
        rows = []
        for t in texts:
            v = np.random.default_rng(int(text_hash(t)[:8], 16)).normal(size=64)
            rows.append(v / np.linalg.norm(v))
        return np.array(rows, dtype=np.float32)

    @property
    def n_embedded(self) -> int:
        return sum(len(c) for c in self.calls)


class FakeTagger:
    def fingerprint(self) -> dict[str, Any]:
        return {"fake": "tagger"}

    def tags(self, texts):
        return [["NNP" if w[:1].isupper() else "NN" for w in t.split()] for t in texts]


class FakeScorer:
    """Equivalent iff the first words match."""

    threshold = 0.5

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def fingerprint(self) -> dict[str, Any]:
        return {"fake": "scorer"}

    def scores(self, pairs):
        self.calls += list(pairs)
        return [1.0 if a.split()[:1] == b.split()[:1] else 0.0 for a, b in pairs]


def resources(root: Path, settings=SETTINGS) -> tuple[Resources, dict[str, FakeEmbedder]]:
    embedders = {"code": FakeEmbedder("fake-code"), "text": FakeEmbedder("fake-text")}
    res = Resources(
        root,
        settings,
        make_embedder=lambda kind: embedders[kind],
        make_tagger=FakeTagger,
        make_scorer=FakeScorer,
    )
    return res, embedders


# --- a fake run on disk ---------------------------------------------------------------------


def verdict(pid: str, idx: int, status: str, program: str | None = None, ref: bool = True):
    return {"prompt_id": pid, "sample_idx": idx, "status": status, "verifier": "code",
            "extracted": program, "reference_ok": ref}  # fmt: skip


def write_verdicts(root: Path, gen_unit: Path, per_shard: list[list[dict[str, Any]]]) -> Path:
    gen = json.loads((gen_unit / MANIFEST).read_text(encoding="utf-8"))
    vdir = root / VERDICTS_DIR / gen_unit.relative_to(root)
    manifest = open_unit(vdir, {"fake": "verdicts"})
    for key, verdicts in zip(sorted(gen["shards"]), per_shard, strict=True):
        entry = gen["shards"][key]
        source = {"generation_jsonl_sha256": entry["jsonl"]["sha256"]}
        write_shard(vdir, manifest, int(key), entry["prompt_ids"], verdicts, None, STAMP,
                    extra={"source": source})  # fmt: skip
    return vdir


HE0 = [LOOP, LOOP_RENAMED, RECURSION, "def has_close_elements(a, b):\n    return False\n"]
HE0_STATUS = ["pass", "pass", "pass", "fail"]


def fake_run(root: Path) -> dict[str, Path]:
    """HumanEval+ (2 shards, verified), NoveltyBench (1 shard) and MATH-500 (not verified)."""
    he = write_generation_unit(
        root, "exp", MODEL, "humanevalplus", "native",
        [
            [gen_record("humanevalplus", "HumanEval/0", p, i) for i, p in enumerate(HE0)],
            [gen_record("humanevalplus", "HumanEval/1", t, i)
             for i, t in enumerate([CLOSED_FORM, LOOP, "no code here"])],
        ],
    )  # fmt: skip
    he0 = zip(HE0_STATUS, HE0, strict=True)
    he_v = write_verdicts(
        root, he,
        [
            [verdict("HumanEval/0", i, s, p) for i, (s, p) in enumerate(he0)],
            [verdict("HumanEval/1", 0, "pass", CLOSED_FORM),
             verdict("HumanEval/1", 1, "fail", LOOP),
             verdict("HumanEval/1", 2, "extraction_failed", None)],
        ],
    )  # fmt: skip
    nb_texts = {
        "curated-0": ["Alpha story one.", "Alpha story one.", "Beta tale of the sea."],
        "curated-1": ["Gamma poem.", "Delta essay about Rome."],
    }
    nb = write_generation_unit(
        root, "exp", MODEL, "noveltybench", "native",
        [[gen_record("noveltybench", pid, t, i)
          for pid, ts in nb_texts.items() for i, t in enumerate(ts)]],
    )  # fmt: skip
    math = write_generation_unit(
        root, "exp", MODEL, "math500", "native",
        [[gen_record("math500", "test/algebra/1.json", "\\boxed{1}", 0)]],
    )  # fmt: skip
    return {"he": he, "he_v": he_v, "nb": nb, "math": math}


def by_prompt(root: Path) -> dict[str, dict[str, Any]]:
    return {r["prompt_id"]: r for r in load_metric_records(root / METRICS_DIR / "exp")}


# --- cache, batching, partition -------------------------------------------------------------


def test_embedding_cache_embeds_only_missing_texts_and_persists(tmp_path: Path) -> None:
    emb = FakeEmbedder()
    cache = EmbeddingCache(tmp_path, emb)
    rel = Path("exp/m/task/native")
    first = cache.get(rel, "shard_0000.program", ["a", "b", "a"])
    assert emb.calls == [["a", "b"]] and np.allclose(first[0], first[2])
    second = cache.get(rel, "shard_0000.program", ["b", "c"])
    assert emb.calls[-1] == ["c"] and np.allclose(second[0], first[1])
    again = EmbeddingCache(tmp_path, emb).get(rel, "shard_0000.program", ["c", "a", "b"])
    assert emb.n_embedded == 3
    assert np.allclose(again, emb.embed(["c", "a", "b"]))
    assert cache.path(rel, "shard_0000.program").exists()
    assert cache.path(rel, "shard_0000.program").parts[-6] == "fake-embedder"


def test_batches_respect_the_padded_token_budget() -> None:
    lengths = [5, 3, 9, 1, 2, 2]
    batches = _batches(lengths, 10)
    assert sorted(i for b in batches for i in b) == list(range(6))
    for b in batches:
        assert len(b) == 1 or max(lengths[i] for i in b) * len(b) <= 10


def test_partition_takes_the_equality_shortcut_and_the_threshold() -> None:
    scorer = FakeScorer()
    texts = ["a x", "a x", "a y", "b z", "b w"]
    assert partition_responses(texts, scorer) == [0, 0, 0, 1, 1]
    assert ("a x", "a x") not in scorer.calls  # identical strings never reach the classifier
    assert ("a x", "a y") in scorer.calls  # scored as (class head, response)


# --- per-prompt strategy metrics --------------------------------------------------------------

CODE = TaskMetrics(view="program", embedder="code", strategy="code")


def vectors_of(emb: FakeEmbedder):
    return lambda view, texts: emb.embed(texts)


def code_samples(statuses, programs, truncated=None, ref=True) -> list[Sample]:
    truncated = truncated or [False] * len(statuses)
    return [
        Sample(i, "text", 10, t, status=s, program=p, reference_ok=ref)
        for i, (s, p, t) in enumerate(zip(statuses, programs, truncated, strict=True))
    ]


def test_strategy_counts_need_two_correct_samples() -> None:
    emb = FakeEmbedder()
    for statuses in (["fail", "fail"], ["pass", "fail"]):
        out = prompt_metrics(code_samples(statuses, [LOOP, RECURSION]), CODE, SETTINGS,
                             vectors_of(emb))  # fmt: skip
        assert out["n_correct"] == statuses.count("pass")
        assert all(out["metrics"][f"{p}_{m}"] is None for p in ("ast", "cluster")
                   for m in ("distinct", "distinct_ratio", "pair_diff"))  # fmt: skip
        assert out["metrics"]["vendi"] == pytest.approx(2.0, abs=0.1)
    out = prompt_metrics(code_samples(HE0_STATUS, HE0), CODE, SETTINGS, vectors_of(emb))
    m = out["metrics"]
    assert out["n_correct"] == 3 and out["correct_idx"] == [0, 1, 2]
    assert (m["ast_distinct"], m["ast_distinct_ratio"]) == (2, pytest.approx(2 / 3))
    assert m["ast_pair_diff"] == pytest.approx(2 / 3)
    assert m["cluster_distinct"] == 2 and out["labels"]["cluster"] == [0, 0, 1]
    assert out["len_correct"] > 0 and out["len_all"] > 0


def test_reference_failures_truncation_and_missing_programs() -> None:
    emb = FakeEmbedder()
    out = prompt_metrics(code_samples(["pass"] * 3, [LOOP, RECURSION, CLOSED_FORM], ref=False),
                         CODE, SETTINGS, vectors_of(emb))  # fmt: skip
    assert out["n_correct"] is None and out["metrics"]["ast_distinct"] is None
    samples = code_samples(["pass"] * 3, [LOOP, RECURSION, None], truncated=[False, True, False])
    out = prompt_metrics(samples, CODE, SETTINGS, vectors_of(emb))
    assert out["semantic_idx"] == [0, 1] and out["n_correct"] == 3
    assert out["metrics"]["ast_distinct"] == 2 and out["n_truncated"] == 1
    strict = SETTINGS.model_copy(
        update={"strategy": SETTINGS.strategy.model_copy(update={"include_truncated": False})}
    )
    out = prompt_metrics(samples, CODE, strict, vectors_of(emb))
    assert out["n_correct"] == 2 and out["metrics"]["ast_distinct"] is None  # one program left


# --- the stage --------------------------------------------------------------------------------


def test_stage_writes_mirrored_shards_and_rerun_is_a_noop(tmp_path: Path) -> None:
    fake_run(tmp_path)
    res, emb = resources(tmp_path)
    results = {r.unit: r for r in metrics_run(tmp_path, "exp", DATASETS, res, MetricsOptions())}
    he = results[f"exp/{MODEL}/humanevalplus/native"]
    assert (he.n_shards, he.n_new, he.n_prompts) == (2, 2, 2)
    assert results[f"exp/{MODEL}/math500/native"].n_waiting == 1  # not verified yet
    out = tmp_path / METRICS_DIR / "exp" / MODEL / "humanevalplus" / "native"
    manifest = json.loads((out / MANIFEST).read_text())
    assert sorted(manifest["shards"]) == ["0000", "0001"]
    assert set(manifest["shards"]["0000"]["source"]) == {
        "generation_jsonl_sha256", "verdict_jsonl_sha256"}  # fmt: skip
    recs = by_prompt(tmp_path)
    he0, he1, nb0 = recs["HumanEval/0"], recs["HumanEval/1"], recs["curated-0"]
    assert he0["metrics"]["ast_distinct"] == 2 and he0["metrics"]["cluster_distinct"] == 2
    assert he0["lineage"] == "lin" and he0["decoding"] == "native"
    assert he1["n_correct"] == 1 and he1["metrics"]["ast_distinct"] is None
    assert he1["semantic_idx"] == [0, 1]
    assert nb0["metrics"]["distinct_classes"] == 2 and nb0["labels"]["partition"] == [0, 0, 1]
    assert nb0["metrics"]["self_bleu"] is not None and nb0["metrics"]["pos_distinct_6"] is not None
    assert (tmp_path / "embeddings" / "fake-code").is_dir()

    n_before = {k: e.n_embedded for k, e in emb.items()}
    res2, emb2 = resources(tmp_path)
    again = metrics_run(tmp_path, "exp", DATASETS, res2, MetricsOptions())
    assert sum(r.n_new for r in again) == 0
    assert all(e.n_embedded == 0 for e in emb2.values()) and n_before["code"] > 0


def test_a_rewritten_verdict_shard_is_redone(tmp_path: Path) -> None:
    paths = fake_run(tmp_path)
    metrics_run(tmp_path, "exp", DATASETS, resources(tmp_path)[0], MetricsOptions())
    vdir = paths["he_v"]
    manifest = json.loads((vdir / MANIFEST).read_text())
    gen = json.loads((paths["he"] / MANIFEST).read_text())
    source = {"generation_jsonl_sha256": gen["shards"]["0001"]["jsonl"]["sha256"]}
    rows = [verdict("HumanEval/1", 0, "pass", CLOSED_FORM), verdict("HumanEval/1", 1, "pass", LOOP),
            verdict("HumanEval/1", 2, "extraction_failed", None)]  # fmt: skip
    write_shard(vdir, manifest, 1, ["HumanEval/1"], rows, None, STAMP, extra={"source": source})
    res, emb = resources(tmp_path)
    results = metrics_run(tmp_path, "exp", DATASETS, res, MetricsOptions())
    assert sum(r.n_new for r in results) == 1
    he1 = by_prompt(tmp_path)["HumanEval/1"]
    assert he1["n_correct"] == 2 and he1["metrics"]["ast_distinct"] == 2
    # code's semantic and strategy views are the same normalized programs, already cached
    assert emb["code"].n_embedded == 0


def test_other_settings_are_refused_unless_recomputed(tmp_path: Path) -> None:
    fake_run(tmp_path)
    metrics_run(tmp_path, "exp", DATASETS, resources(tmp_path)[0], MetricsOptions())
    other = SETTINGS.model_copy(
        update={"strategy": SETTINGS.strategy.model_copy(update={"code_cluster_threshold": 0.5})}
    )
    with pytest.raises(FingerprintMismatchError):
        metrics_run(tmp_path, "exp", DATASETS, resources(tmp_path, other)[0], MetricsOptions())
    res, emb = resources(tmp_path, other)
    results = metrics_run(tmp_path, "exp", DATASETS, res, MetricsOptions(recompute=True))
    assert sum(r.n_new for r in results) == 3  # two code shards, one NoveltyBench shard
    assert all(e.n_embedded == 0 for e in emb.values())  # cached embeddings are reused


def test_limit_and_dry_run(tmp_path: Path) -> None:
    fake_run(tmp_path)
    res, _ = resources(tmp_path)
    dry = metrics_run(tmp_path, "exp", DATASETS, res, MetricsOptions(dry_run=True))
    assert sum(r.n_new for r in dry) == 3 and not (tmp_path / METRICS_DIR).exists()
    metrics_run(tmp_path, "exp", DATASETS, res, MetricsOptions(limit=1))
    assert set(by_prompt(tmp_path)) == {"HumanEval/0", "curated-0"}
    metrics_run(tmp_path, "exp", DATASETS, res, MetricsOptions())
    assert set(by_prompt(tmp_path)) == {"HumanEval/0", "HumanEval/1", "curated-0", "curated-1"}


def test_metric_directories_are_reserved_run_names() -> None:
    assert {"metrics", "embeddings", "verdicts", "reruns"} <= RESERVED_RUN_NAMES


def test_cli_runs_logs_usage_and_prints_the_report(tmp_path: Path, monkeypatch, capsys) -> None:
    import homog.metrics.cli as cli

    config = tmp_path / "exp.yaml"
    config.write_text(
        "name: exp\nbackend: transformers\nseed: 1\nk: 3\ndecoders: [native]\n"
        "models:\n  - {lineage: cpu_smoke, stage: smoke}\n"
        "tasks:\n  - {task: humanevalplus}\n  - {task: noveltybench}\n"
    )
    out = tmp_path / "out"
    fake_run(out)
    monkeypatch.setattr(cli, "HFEmbedder", lambda spec, device: FakeEmbedder(spec.key))
    monkeypatch.setattr(cli, "SpacyTagger", lambda model: FakeTagger())
    monkeypatch.setattr(cli, "NoveltyBenchClassifier", lambda spec, device: FakeScorer())
    argv = ["--config", str(config), "--config-dir", str(REPO / "configs"),
            "--output-root", str(out), "--device", "cpu"]  # fmt: skip
    with pytest.raises(SystemExit, match="--task"):
        cli.main([*argv, "--task", "mbppplus"])
    assert cli.main([*argv, "--task", "humanevalplus", "--task", "noveltybench"]) == 0
    printed = capsys.readouterr().out
    assert f"exp/{MODEL}/humanevalplus/native: 2 new of 2 shards, 2 prompts" in printed
    assert "=== humanevalplus-test / native" in printed and "ast_distinct" in printed
    (event,) = read_usage(out / USAGE_FILE)
    assert event["event"] == "metrics" and event["prompts"] == 4


# --- aggregation and length control -----------------------------------------------------------

AGG = AggregateSettings(n_bootstrap=400, seed=1, min_length_df=10)


def test_length_control_removes_a_pure_length_effect() -> None:
    rng = np.random.default_rng(0)
    p, c = 60, 3
    base = rng.normal(size=(p, 1))
    x = np.log(500) + np.array([0.0, 0.7, -0.5]) + rng.normal(scale=0.3, size=(p, c))
    y = base + 0.4 * x  # longer outputs score higher; no cell effect at all
    est = estimate(y, np.exp(x), AGG)
    assert np.ptp(est.raw) > 0.3
    assert est.adjusted == pytest.approx(np.full(c, est.adjusted.mean()), abs=1e-9)
    assert est.slope == pytest.approx(0.4)
    assert est.slope_ci[0] <= 0.4 <= est.slope_ci[1]
    assert np.all(est.raw_ci[0] <= est.raw) and np.all(est.raw <= est.raw_ci[1])


def test_length_control_keeps_a_true_cell_effect() -> None:
    rng = np.random.default_rng(1)
    p = 80
    x = np.log(400) + rng.normal(scale=0.4, size=(p, 2))  # length unrelated to the cell
    y = rng.normal(size=(p, 1)) + np.array([0.0, 1.0]) + rng.normal(scale=0.05, size=(p, 2))
    est = estimate(y, np.exp(x), AGG)
    assert est.adjusted[1] - est.adjusted[0] == pytest.approx(1.0, abs=0.05)
    assert abs(est.slope) < 0.05


def test_length_control_needs_residual_degrees_of_freedom() -> None:
    y, length = np.array([[1.0, 2.0], [2.0, 3.5]]), np.array([[100.0, 300.0], [120.0, 200.0]])
    est = estimate(y, length, AGG)
    assert est.length_df == 0 and np.all(np.isnan(est.adjusted))
    assert est.raw == pytest.approx([1.5, 2.75])
    one = estimate(np.array([[1.0], [3.0]]), np.array([[10.0], [20.0]]), AGG)
    assert one.adjusted == pytest.approx(one.raw)


def _rec(model: str, pid: str, metrics: dict[str, Any], length: float = 100.0) -> dict[str, Any]:
    return {"task": "humanevalplus", "split": "test", "decoding": "native", "model_id": model,
            "revision": "a" * 40, "prompt_format": "chat", "prompt_id": pid, "metrics": metrics,
            "len_all": length, "len_correct": length}  # fmt: skip


def test_report_pairs_prompts_across_cells_and_lists_undefined_metrics() -> None:
    records = [
        _rec("a", "p1", {"vendi": 2.0, "ast_distinct": 2}),
        _rec("a", "p2", {"vendi": 3.0, "ast_distinct": None}),
        _rec("b", "p1", {"vendi": 1.0, "ast_distinct": None}),
        _rec("b", "p2", {"vendi": None, "ast_distinct": None}),
    ]
    report = metrics_report(records, SETTINGS.model_copy(update={"aggregate": AGG}))
    vendi = report[report.metric == "vendi"].set_index("model")
    assert list(vendi.prompts) == [1, 1] and list(vendi.defined) == [2, 1]
    assert vendi.loc["a@aaaaaaaaaaaa", "raw"] == 2.0 and vendi.loc["b@aaaaaaaaaaaa", "raw"] == 1.0
    ast = report[report.metric == "ast_distinct"]
    assert list(ast.prompts) == [0, 0] and ast.raw.isna().all() and list(ast.defined) == [1, 0]


# --- annotation kit ---------------------------------------------------------------------------


def test_cohen_kappa_and_majority() -> None:
    # 50 items: 20 both yes, 15 both no, 5 only A yes, 10 only B yes -> kappa 0.4
    a = [True] * 20 + [False] * 15 + [True] * 5 + [False] * 10
    b = [True] * 20 + [False] * 15 + [False] * 5 + [True] * 10
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    assert cohen_kappa([True, True], [True, True]) is None
    two = [{"p1": True, "p2": True, "p3": None}, {"p1": True, "p2": False, "p3": True}]
    assert majority(two) == ({"p1": True}, 2)
    three = [{"p": True}, {"p": False}, {"p": True}]
    assert majority(three) == ({"p": True}, 0)
    assert parse_label(" y ") is True and parse_label("N") is False and parse_label("") is None
    with pytest.raises(ValueError):
        parse_label("maybe")


def _cand(stratum: str, prompt: str, i: int) -> Candidate:
    return Candidate("code", "humanevalplus", "test", prompt, "lin", stratum, "sft", None,
                     "org/m", "a" * 40, "chat", "native", 0, i, i + 1,
                     f"def f():\n    return {i}\n", f"def g():\n    return {i + 1}\n")  # fmt: skip


def test_stratified_sample_shares_equally_and_redistributes() -> None:
    cands = (
        [_cand("big", "p1", i) for i in range(90)]
        + [_cand("big", "p2", i) for i in range(10)]
        + [_cand("small", "q", i) for i in range(5)]
        + [_cand("mid", f"r{i % 5}", i) for i in range(50)]
    )
    picked = stratified_sample(cands, 60, seed=3)
    assert len(picked) == len(set(picked)) == 60
    counts = {s: sum(c.stage == s for c in picked) for s in ("big", "small", "mid")}
    assert counts["small"] == 5 and abs(counts["big"] - counts["mid"]) <= 1
    big = [c for c in picked if c.stage == "big"]
    assert sum(c.prompt_id == "p2" for c in big) == min(10, len(big) // 2)
    assert stratified_sample(cands, 60, seed=3) == picked
    assert len(stratified_sample(cands, 1000, seed=3)) == len(cands)


def test_annotation_files_hide_the_stage_and_keep_a_consistent_key(tmp_path: Path) -> None:
    pairs = [_cand("sft", "HumanEval/0", i) for i in range(20)]
    problems = {("humanevalplus", "test", "HumanEval/0"): "def f(): ..."}
    paths = write_annotation_set(pairs, problems, tmp_path, seed=7)
    assert [p.name for p in paths] == ["annotator_1.csv", "annotator_2.csv", "key.csv"]
    ann = read_rows(tmp_path / "annotator_1.csv")
    with (tmp_path / "annotator_1.csv").open() as fh:
        assert next(csv.reader(fh)) == ANNOTATOR_COLUMNS
    key = {r["pair_id"]: r for r in read_rows(tmp_path / "key.csv")}
    swapped = 0
    for row in ann:
        k = key[row["pair_id"]]
        assert (row["sol_a"], row["sol_b"]) == (k["sol_a"], k["sol_b"])
        assert row["sol_a"] == f"def f():\n    return {k['sample_a']}\n" or row["sol_a"].startswith(
            "def g"
        )
        swapped += row["sol_a"].startswith("def g")
        assert "sft" not in row.values() and row["same_strategy"] == ""
    assert 0 < swapped < 20
    assert set(read_labels(tmp_path / "annotator_2.csv").values()) == {None}


def test_collect_candidates_uses_distinct_correct_solutions_of_one_cell(tmp_path: Path) -> None:
    fake_run(tmp_path)
    cands = collect_candidates(tmp_path, "exp", DATASETS, "code", include_truncated=True)
    assert {(c.prompt_id, c.sample_a, c.sample_b) for c in cands} == {
        ("HumanEval/0", 0, 1), ("HumanEval/0", 0, 2), ("HumanEval/0", 1, 2)}  # fmt: skip
    assert all(c.generation_shard == 0 and c.stage == "st" for c in cands)


def test_auto_judgments_and_threshold_sweep() -> None:
    rows = [
        {"pair_id": "P1", "domain": "code", "sol_a": LOOP, "sol_b": LOOP_RENAMED},
        {"pair_id": "P2", "domain": "code", "sol_a": LOOP, "sol_b": RECURSION},
    ]
    auto = auto_judgments(rows, FakeEmbedder().embed, threshold=0.08)
    assert auto["P1"].ast_same and auto["P1"].embedding_same
    assert auto["P1"].distance == pytest.approx(0.0, abs=1e-6)
    assert not auto["P2"].ast_same and not auto["P2"].embedding_same
    gold = {"P1": True, "P2": False}
    a = agreement({k: v.embedding_same for k, v in auto.items()}, gold)
    assert (a.n, a.accuracy, a.both_same, a.both_diff) == (2, 1.0, 1, 1)
    sweep = dict(threshold_sweep({k: v.distance for k, v in auto.items()}, gold, [0.01, 2.0]))
    assert sweep[0.01].accuracy == 1.0 and sweep[2.0].accuracy == 0.5


def test_fake_embedder_is_deterministic() -> None:
    e = FakeEmbedder()
    assert np.allclose(e.embed(["x"]), e.embed(["x"]))
    assert hashlib.sha256(b"x").hexdigest() == text_hash("x")


def test_spacy_tagger_gives_penn_treebank_tags() -> None:
    pytest.importorskip("en_core_web_sm")
    from homog.metrics.pos import SpacyTagger

    tagger = SpacyTagger()
    assert tagger.tags(["The cat sat on the mat."]) == [["DT", "NN", "VBD", "IN", "DT", "NN", "."]]
    assert tagger.fingerprint()["model"] == "en_core_web_sm"


def test_calibration_sets_label_every_pair_of_a_problem() -> None:
    from homog.metrics.calibration import calibration_pairs

    rows, gold = calibration_pairs("code")
    assert (len(rows), sum(gold.values())) == (86, 14)
    assert len({r["pair_id"] for r in rows}) == len(rows)
    rows, gold = calibration_pairs("math")
    assert (len(rows), sum(gold.values())) == (42, 10)


# --- samples with no answer (D-079) -----------------------------------------------------------

MATH = TaskMetrics(view="response", embedder="text", strategy="math")
NOVELTY = TaskMetrics(view="response", embedder="text", lexical=True, partition=True)


def test_samples_with_no_answer_are_left_out_of_the_answer_views() -> None:
    emb = FakeEmbedder()
    texts = ["The answer is 1/2.", "", "Wait, the answer is 3.", "  "]
    samples = [
        Sample(i, t, 10, not t.strip(), status="pass" if t.strip() else "fail",
               full_text="<think>long</think>" + t, entropy_mean=1.0)
        for i, t in enumerate(texts)
    ]  # fmt: skip
    out = prompt_metrics(samples, MATH, SETTINGS, vectors_of(emb))
    assert out["n_no_answer"] == 2 and out["answered_idx"] == [0, 2]
    assert out["semantic_idx"] == [0, 2]
    assert out["metrics"]["vendi"] == pytest.approx(2.0, abs=0.1)  # not pulled down by blanks
    assert out["metrics"]["token_entropy"] == 1.0  # the whole output keeps every sample
    one = prompt_metrics(samples[:2], MATH, SETTINGS, vectors_of(emb))
    assert one["metrics"]["vendi"] is None and one["metrics"]["cosine_distance"] is None


def test_open_ended_metrics_skip_blank_responses_and_need_two_answers() -> None:
    emb, tagger, scorer = FakeEmbedder(), FakeTagger(), FakeScorer()
    texts = ["Alpha one", "", "Beta two", "Alpha three"]
    samples = [Sample(i, t, 5, False) for i, t in enumerate(texts)]

    def partition(ts):
        return partition_responses(ts, scorer)

    out = prompt_metrics(samples, NOVELTY, SETTINGS, vectors_of(emb), tagger.tags, partition)
    assert out["n_no_answer"] == 1
    assert out["labels"]["partition"] == [0, 1, 0]  # aligned with answered_idx [0, 2, 3]
    assert out["metrics"]["distinct_classes"] == 2
    assert out["metrics"]["distinct_1"] is not None
    lone = [Sample(0, "Alpha", 5, False), Sample(1, "", 5, True)]
    out = prompt_metrics(lone, NOVELTY, SETTINGS, vectors_of(emb), tagger.tags, partition)
    assert out["metrics"]["distinct_classes"] is None and out["metrics"]["self_bleu"] is None
    assert out["metrics"]["distinct_1"] is None and out["metrics"]["vendi"] is None


def test_the_report_gives_each_cells_share_of_samples_with_no_answer() -> None:
    a = {**_rec("org/a", "p0", {"vendi": 1.0}), "n_samples": 4, "n_no_answer": 1}
    b = {**_rec("org/a", "p1", {"vendi": 2.0}), "n_samples": 4, "n_no_answer": 0}
    report = metrics_report([a, b], SETTINGS, ["vendi"])
    assert report["no_answer_share"].tolist() == [0.125]
