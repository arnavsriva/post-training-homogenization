import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from homog.models.registry import DatasetEntry
from homog.tasks.loading import load_task_prompts, read_rows
from homog.tasks.prompts import (
    TaskPrompt,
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
    assert p.prompt_id == "Mbpp/734"
    assert p.prompt == '"""\nWrite a function. \nassert f([1,2,3]) == 20\n"""\n'
    assert mbppplus_prompt("no url", "assert x") == '"""\nno url\nassert x\n"""\n'


def test_reference_solutions_are_kept_for_fewshot_exemplars() -> None:
    row = {"task_id": "HumanEval/0", "prompt": "def f():\n", "entry_point": "f"}
    (he,) = parse_rows("humanevalplus", [{**row, "canonical_solution": "    return 1\n"}], "t")
    assert he.meta["solution"] == "    return 1\n"
    mbpp = {"task_id": 2, "prompt": "Do it.", "test_list": ["assert f()"], "code": "def f(): 1"}
    assert parse_rows("mbppplus", [mbpp], "test")[0].meta["solution"] == "def f(): 1"
    (no_solution,) = parse_rows("humanevalplus", [row], "t")
    assert "solution" not in no_solution.meta


def test_other_parsers_keep_ids_and_metadata() -> None:
    (he,) = parse_rows(
        "humanevalplus",
        [{"task_id": "HumanEval/0", "prompt": "def f():\n", "entry_point": "f"}],
        "test",
    )
    assert (he.prompt_id, he.meta["entry_point"]) == ("HumanEval/0", "f")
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
    assert (m.prompt_id, m.prompt, m.meta["answer"], m.meta["level"]) == (
        "test/algebra/1.json",
        "1+1?",
        "2",
        "1",
    )
    assert m.meta["solution"] == "So $\\boxed{2}$."
    (nb,) = parse_rows("noveltybench", [{"id": "curated-0", "prompt": "Tell me"}], "curated")
    assert (nb.prompt_id, nb.split) == ("curated-0", "curated")


def test_duplicate_ids_and_unknown_tasks_are_rejected() -> None:
    rows = [{"id": "a", "prompt": "x"}, {"id": "a", "prompt": "y"}]
    with pytest.raises(ValueError, match="duplicate"):
        parse_rows("noveltybench", rows, "curated")
    with pytest.raises(KeyError):
        parse_rows("gsm8k", [], "test")


def _prompts(n: int) -> list[TaskPrompt]:
    return [TaskPrompt("math500", "test", f"id{i}", f"q{i}") for i in range(n)]


def test_select_subset_is_seeded_ordered_and_complete_when_unbounded() -> None:
    ps = _prompts(50)
    a = select_subset(ps, 10, subset_seed=0)
    assert a == select_subset(ps, 10, subset_seed=0)
    assert a != select_subset(ps, 10, subset_seed=1)
    assert len(a) == 10
    assert [ps.index(p) for p in a] == sorted(ps.index(p) for p in a)
    assert select_subset(ps, None, 0) == ps
    assert select_subset(ps, 500, 0) == ps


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
    assert (p.split, p.prompt_id) == ("wildchat", "w1")
    with pytest.raises(ValueError, match="unknown split"):
        entry.split_file("nope")
    assert entry.split_file(None) == ("curated", "c.parquet")
