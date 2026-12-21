"""Where this process runs, for provenance (D-073): colab, modal or local.

The Modal image and the Colab notebook set HOMOG_PLATFORM; without it the platform is guessed
from the variables each service sets in its containers. Every generation record and usage row
stores the result next to the GPU name, so a cell's samples can always be traced to one
platform (D-072: each lineage stays on one).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

PLATFORM_ENV = "HOMOG_PLATFORM"
PLATFORMS = ("colab", "modal", "local")
Platform = Literal["colab", "modal", "local"]


def detect_platform(env: Mapping[str, str] | None = None) -> Platform:
    env = os.environ if env is None else env
    named = env.get(PLATFORM_ENV)
    if named:
        if named not in PLATFORMS:
            raise ValueError(f"{PLATFORM_ENV}={named!r}: expected one of {PLATFORMS}")
        return named  # type: ignore[return-value]
    if env.get("MODAL_TASK_ID") or env.get("MODAL_IMAGE_ID"):
        return "modal"
    if env.get("COLAB_RELEASE_TAG") or env.get("COLAB_BACKEND_VERSION"):
        return "colab"
    return "local"
