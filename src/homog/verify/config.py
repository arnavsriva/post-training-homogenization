"""Verification settings, read from configs/verify.yaml (D-041 to D-045)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CodeSettings(_Strict):
    timeout_factor: float = Field(4.0, gt=0)
    min_timeout_s: float = Field(4.0, gt=0)
    max_timeout_s: float = Field(60.0, gt=0)
    memory_mb: int = Field(4096, gt=0)

    def timeout_for(self, reference_wall_s: float | None) -> float:
        if reference_wall_s is None:
            return self.max_timeout_s
        return min(
            self.max_timeout_s, max(self.min_timeout_s, self.timeout_factor * reference_wall_s)
        )


class MathSettings(_Strict):
    parse_timeout_s: int = Field(5, gt=0)
    verify_timeout_s: int = Field(5, gt=0)
    hard_timeout_s: float = Field(30.0, gt=0)
    float_rounding: int = 6
    numeric_precision: int = 15


class PassAtKSettings(_Strict):
    max_k: int = Field(16, gt=0)
    n_bootstrap: int = Field(10000, gt=0)
    confidence: float = Field(0.95, gt=0, lt=1)
    seed: int = 20261201


class GradingSettings(_Strict):
    """Extra stop strings applied to base few-shot outputs before grading (D-045), per task.

    For a base model that runs on into the next exemplar in a form the generation stop strings
    missed; such samples are then cut and not counted as truncated, without regenerating.
    """

    base_fewshot_extra_stops: dict[str, tuple[str, ...]] = {}

    def extra_stops(self, task: str) -> tuple[str, ...]:
        return self.base_fewshot_extra_stops.get(task, ())


class TruncationSettings(_Strict):
    """When a cell's truncation is flagged, and the budget its rerun gets (D-045)."""

    flag_rate: float = Field(0.05, ge=0, lt=1)  # flag a cell above this share of samples
    # max_new_tokens of a rerun, per task; a task left out is not rerun. The rerun's
    # max_model_len is raised to fit the longest rerun input plus this budget.
    rerun_max_new_tokens: dict[str, int] = {
        "humanevalplus": 4096,
        "mbppplus": 4096,
        "math500": 4096,
        "noveltybench": 4096,
    }


class VerifySettings(_Strict):
    code: CodeSettings = CodeSettings()
    math: MathSettings = MathSettings()
    grading: GradingSettings = GradingSettings()
    passk: PassAtKSettings = PassAtKSettings()
    truncation: TruncationSettings = TruncationSettings()


def load_verify_settings(path: Path) -> VerifySettings:
    with path.open(encoding="utf-8") as fh:
        return VerifySettings.model_validate(yaml.safe_load(fh) or {})
