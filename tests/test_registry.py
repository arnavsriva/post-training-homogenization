from pathlib import Path

import pytest
from pydantic import ValidationError

from homog.models.registry import load_dataset_registry, load_model_registry

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_registries_load() -> None:
    models = load_model_registry(REPO_ROOT / "configs" / "models.yaml")
    datasets = load_dataset_registry(REPO_ROOT / "configs" / "datasets.yaml")
    assert "olmo3_7b_instruct" in models.lineages
    assert [s.stage for s in models.lineages["olmo3_7b_instruct"].stages] == [
        "base",
        "sft_think_warmstart",
        "sft",
        "dpo",
        "rlvr",
    ]
    assert {d.task for d in datasets.datasets} >= {"humanevalplus", "mbppplus", "math500"}


def test_unique_models_dedups_and_marks_required(tmp_path: Path) -> None:
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        """
lineages:
  a:
    description: required lineage
    stages:
      - {stage: base, model_id: org/base}
      - {stage: sft, model_id: org/sft}
  b:
    description: optional lineage sharing the base
    required: false
    stages:
      - {stage: base, model_id: org/base}
      - {stage: rl, model_id: org/rl}
""",
        encoding="utf-8",
    )
    reg = load_model_registry(cfg)
    assert reg.unique_models() == [
        ("org/base", "main", True),
        ("org/sft", "main", True),
        ("org/rl", "main", False),
    ]
    assert reg.roles("org/base") == ["a/base", "b/base"]


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        """
lineages:
  a:
    description: typo in a stage key
    stages:
      - {stage: base, model_idd: org/base}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_model_registry(cfg)
