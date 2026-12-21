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


def test_stage_kinds_formats_and_recommended_decoding() -> None:
    models = load_model_registry(REPO_ROOT / "configs" / "models.yaml")
    olmo = models.lineages["olmo3_7b_instruct"].stages
    assert [s.kind for s in olmo] == ["base", "sft", "sft", "dpo", "rlvr"]
    # Think-SFT reasons before it answers (reasoning_chat, D-070)
    assert [s.prompt_format for s in olmo] == ["base_fewshot", "reasoning_chat"] + ["chat"] * 3
    # Read from the pinned cards / generation_config.json on 2026-12-01 (D-025, D-037).
    final = olmo[-1].recommended_decoding
    assert final is not None and (final.temperature, final.top_p) == (0.6, 0.95)
    tulu = models.lineages["tulu3_8b"].stages[-1].recommended_decoding
    assert tulu is not None and (tulu.temperature, tulu.top_p) == (0.6, 0.9)
    assert olmo[0].recommended_decoding is None  # the base card recommends nothing
    for lineage in models.lineages.values():
        for st in lineage.stages:
            assert (st.kind == "base") == (st.prompt_format == "base_fewshot")


def test_stage_kind_is_required_and_checked(tmp_path: Path) -> None:
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "lineages:\n  a:\n    description: x\n    stages:\n"
        "      - {stage: base, kind: pretrain, model_id: org/base}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_model_registry(cfg)


def test_unique_models_dedups_and_marks_required(tmp_path: Path) -> None:
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        """
lineages:
  a:
    description: required lineage
    stages:
      - {stage: base, kind: base, model_id: org/base}
      - {stage: sft, kind: sft, model_id: org/sft}
  b:
    description: optional lineage sharing the base
    required: false
    stages:
      - {stage: base, kind: base, model_id: org/base}
      - {stage: rl, kind: rlvr, model_id: org/rl}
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
      - {stage: base, kind: base, model_idd: org/base}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_model_registry(cfg)
