"""Verification settings, read from configs/verify.yaml (D-041 to D-043)."""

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


class VerifySettings(_Strict):
    code: CodeSettings = CodeSettings()
    math: MathSettings = MathSettings()
    passk: PassAtKSettings = PassAtKSettings()


def load_verify_settings(path: Path) -> VerifySettings:
    with path.open(encoding="utf-8") as fh:
        return VerifySettings.model_validate(yaml.safe_load(fh) or {})
