import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from homog.models.registry import DatasetEntry
from homog.tasks.loading import load_task_prompts, read_rows
from homog.tasks.prompts import (
    Prompt,
    first_n,
    mbppplus_prompt,
    parse_rows,
    select_subset,
)


def test_mbppplus_prompt_matches_evalplus_format_and_strips_urls() -> None:
    rows = [
        {
            "task_id": 734,
            "prompt": "Write a function. https://www.geeksforgeeks.org/some-page/",
            "test_list": ["assert f([1,2,3]) == 20", "assert f([1]) == 1"],
        }
    ]
    (p,) = parse_rows("mbppplus", rows, "test")
    assert p.id == "Mbpp/734"
    assert p.text == '"""\nWrite a function. \nassert f([1,2,3]) == 20\n"""\n'
    assert mbppplus_prompt("no url", "assert x") == '"""\nno url\nassert x\n"""\n'


def test_reference_solutions_are_kept_for_fewshot_exemplars() -> None:
    row = {"task_id": "HumanEval/0", "prompt": "def f():\n", "entry_point": "f"}
    (he,) = parse_rows("humanevalplus", [{**row, "canonical_solution": "    return 1\n"}], "t")
    assert he.metadata["solution"] == "    return 1\n"
    mbpp = {"task_id": 2, "prompt": "Do it.", "test_list": ["assert f()"], "code": "def f(): 1"}
    assert parse_rows("mbppplus", [mbpp], "test")[0].metadata["solution"] == "def f(): 1"
    (no_solution,) = parse_rows("humanevalplus", [row], "t")
    assert "solution" not in no_solution.metadata


def test_other_parsers_keep_ids_and_metadata() -> None:
    (he,) = parse_rows(
        "humanevalplus",
        [{"task_id": "HumanEval/0", "prompt": "def f():\n", "entry_point": "f"}],
        "test",
    )
    assert (he.id, he.metadata["entry_point"]) == ("HumanEval/0", "f")
    (m,) = parse_rows(
        "math500",
        [
            {
                "unique_id": "test/algebra/1.json",
                "problem": "1+1?",
                "answer": "2",
                "subject": "Algebra",
                "level": 1,
                "solution": "So $\\boxed{2}$.",
            }
        ],
        "test",
    )
    assert (m.id, m.text, m.metadata["answer"], m.metadata["level"]) == (
        "test/algebra/1.json",
        "1+1?",
        "2",
        "1",
    )
    assert m.metadata["solution"] == "So $\\boxed{2}$."
    (nb,) = parse_rows("noveltybench", [{"id": "curated-0", "prompt": "Tell me"}], "curated")
    assert (nb.id, nb.split) == ("curated-0", "curated")


def test_duplicate_ids_and_unknown_tasks_are_rejected() -> None:
    rows = [{"id": "a", "prompt": "x"}, {"id": "a", "prompt": "y"}]
    with pytest.raises(ValueError, match="duplicate"):
        parse_rows("noveltybench", rows, "curated")
    with pytest.raises(KeyError):
        parse_rows("gsm8k", [], "test")


def _prompts(n: int) -> list[Prompt]:
    return [Prompt(f"id{i}", "math500", f"q{i}", split="test") for i in range(n)]


def test_select_subset_is_seeded_ordered_and_complete_when_unbounded() -> None:
    ps = _prompts(50)
    a = select_subset(ps, 10, subset_seed=0)
    assert a == select_subset(ps, 10, subset_seed=0)
    assert a != select_subset(ps, 10, subset_seed=1)
    assert len(a) == 10
    assert [ps.index(p) for p in a] == sorted(ps.index(p) for p in a)
    assert select_subset(ps, None, 0) == ps
    assert select_subset(ps, 500, 0) == ps


@pytest.mark.parametrize("n_all", [161, 375, 497])
def test_seeded_subsets_nest(n_all: int) -> None:
    """A smaller seeded subset lies inside a larger one of the same task (D-060). random.sample
    draws both from the same pool sequence for populations up to 1,045, so the first 100 picks
    of the 200 are the 100. (D-062's experiments share one 150-prompt subset, inside main.yaml's
    full tasks, so their reuse does not depend on this.)"""
    ps = _prompts(n_all)
    s100 = {p.id for p in select_subset(ps, 100, subset_seed=0)}
    s200 = {p.id for p in select_subset(ps, 200, subset_seed=0)}
    assert len(s100) == 100 and s100 <= s200


def test_read_rows_parquet_and_jsonl(tmp_path: Path) -> None:
    pq.write_table(pa.table({"id": ["a"], "prompt": ["x"]}), tmp_path / "d.parquet")
    (tmp_path / "d.jsonl").write_text(json.dumps({"id": "b", "prompt": "y"}) + "\n\n")
    assert read_rows(tmp_path / "d.parquet") == [{"id": "a", "prompt": "x"}]
    assert read_rows(tmp_path / "d.jsonl") == [{"id": "b", "prompt": "y"}]
    with pytest.raises(ValueError):
        read_rows(tmp_path / "d.csv")


def test_load_task_prompts_uses_pinned_revision_and_split(tmp_path: Path) -> None:
    pq.write_table(pa.table({"id": ["w1"], "prompt": ["x"]}), tmp_path / "w.parquet")
    entry = DatasetEntry(
        task="noveltybench",
        repo_id="org/nb",
        domain="open_ended",
        revision="abc",
        default_split="curated",
        files={"curated": "c.parquet", "wildchat": "w.parquet"},
    )
    calls = []

    def fake_download(repo_id: str, filename: str, revision: str) -> str:
        calls.append((repo_id, filename, revision))
        return str(tmp_path / filename)

    (p,) = load_task_prompts(entry, "wildchat", download=fake_download)
    assert calls == [("org/nb", "w.parquet", "abc")]
    assert (p.split, p.id) == ("wildchat", "w1")
    with pytest.raises(ValueError, match="unknown split"):
        entry.split_file("nope")
    assert entry.split_file(None) == ("curated", "c.parquet")


def test_prompt_is_the_common_type_with_stable_fields() -> None:
    p = Prompt("HumanEval/0", "humanevalplus", "def f():\n", {"entry_point": "f"}, split="test")
    assert (p.id, p.task, p.text, p.metadata, p.split) == (
        "HumanEval/0",
        "humanevalplus",
        "def f():\n",
        {"entry_point": "f"},
        "test",
    )
    with pytest.raises(TypeError):
        Prompt("a", "t", "x", {}, "test")  # type: ignore[misc]  (split is keyword-only)


def test_code_metadata_carries_harness_entry_point_and_reference() -> None:
    harness = "def check(candidate):\n    pass\n"
    (he,) = parse_rows(
        "humanevalplus",
        [
            {
                "task_id": "HumanEval/0",
                "prompt": "def f():\n",
                "entry_point": "f",
                "canonical_solution": "    return 1\n",
                "test": harness,
            }
        ],
        "test",
    )
    assert he.metadata["test"] == harness
    assert he.metadata["reference"] == "def f():\n    return 1\n"
    mbpp_test = "inputs = [[1]]\nfor i, (inp, exp) in enumerate(zip(inputs, [1])):\n"
    mbpp_test += "    assertion(bell_Number(*inp), exp, 0)\n"
    row = {
        "task_id": 608,
        "prompt": "Find the bell number.",
        "test_list": ["assert bell_Number(2) == 2"],
        "code": "def bell_Number(n):\n    return n\n",
        "test_imports": ["import math"],
        "test": mbpp_test,
    }
    (m,) = parse_rows("mbppplus", [row], "test")
    assert m.metadata["entry_point"] == "bell_Number"
    assert m.metadata["test_imports"] == "import math"
    assert m.metadata["reference"] == "import math\ndef bell_Number(n):\n    return n\n"


def test_first_n_keeps_dataset_order_for_pilots(tmp_path: Path) -> None:
    ps = _prompts(5)
    assert first_n(ps, 2) == ps[:2] and first_n(ps, None) == ps and first_n(ps, 99) == ps
    with pytest.raises(ValueError):
        first_n(ps, 0)
    ids = [f"curated-{i}" for i in range(4)]
    pq.write_table(pa.table({"id": ids, "prompt": ["x"] * 4}), tmp_path / "c.parquet")
    entry = DatasetEntry(
        task="noveltybench",
        repo_id="org/nb",
        domain="open_ended",
        revision="abc",
        default_split="curated",
        files={"curated": "c.parquet"},
    )
    got = load_task_prompts(entry, None, download=lambda r, f, v: str(tmp_path / f), limit=3)
    assert [p.id for p in got] == ids[:3]
