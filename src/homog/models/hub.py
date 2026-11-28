"""Read-only Hugging Face Hub inspection: existence, access, revisions, sizes.

Nothing here downloads weights. The only file fetched is tokenizer_config.json
(a few KB), and only when a repo has no standalone chat template file.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, Protocol

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

Status = Literal["ok", "missing", "revision_missing", "gated_no_access", "error"]

WEIGHT_SUFFIXES: tuple[str, ...] = (".safetensors",)
LEGACY_WEIGHT_SUFFIXES: tuple[str, ...] = (".bin", ".pt", ".pth")
CHAT_TEMPLATE_FILES: frozenset[str] = frozenset({"chat_template.jinja", "chat_template.json"})


class Sibling(Protocol):
    rfilename: str
    size: int | None


@dataclass
class RepoReport:
    repo_id: str
    repo_type: Literal["model", "dataset"]
    revision: str
    required: bool
    roles: list[str] = field(default_factory=list)
    status: Status = "ok"
    error: str | None = None
    sha: str | None = None
    last_modified: str | None = None
    gated: str | None = None  # "no", "auto" or "manual"
    license: str | None = None
    n_params: int | None = None
    param_dtypes: dict[str, int] | None = None
    weight_bytes: int | None = None
    total_bytes: int | None = None
    n_files: int | None = None
    has_chat_template: bool | None = None
    weights_fingerprint: str | None = None  # identical weights <=> identical fingerprint


@dataclass
class DiscoveryHit:
    repo_id: str
    last_modified: str | None
    gated: str | None


def step_number(branch: str) -> int:
    """Training step encoded in a branch name such as "step_050" or "step1200"."""
    m = re.search(r"(\d+)", branch)
    if m is None:
        raise ValueError(f"no step number in branch name {branch!r}")
    return int(m.group(1))


def filter_step_branches(branches: Iterable[str], pattern: str) -> list[str]:
    """Branches matching `pattern`, sorted by step number."""
    rx = re.compile(pattern)
    return sorted((b for b in branches if rx.match(b)), key=step_number)


def weight_bytes(siblings: Iterable[Sibling]) -> int | None:
    """Total size of weight files; safetensors preferred, legacy formats as fallback."""
    files = list(siblings)
    for suffixes in (WEIGHT_SUFFIXES, LEGACY_WEIGHT_SUFFIXES):
        sizes = [s.size for s in files if s.rfilename.endswith(suffixes)]
        if sizes:
            return None if any(sz is None for sz in sizes) else sum(sz for sz in sizes if sz)
    return None


def weights_fingerprint(siblings: Iterable[Sibling]) -> str | None:
    """Hash of (filename, LFS sha256) over weight files: equal iff the weights are equal."""
    files = list(siblings)
    for suffixes in (WEIGHT_SUFFIXES, LEGACY_WEIGHT_SUFFIXES):
        pairs = []
        for s in files:
            if s.rfilename.endswith(suffixes):
                lfs = getattr(s, "lfs", None)
                sha = getattr(lfs, "sha256", None) if lfs is not None else None
                if sha is None:
                    return None
                pairs.append(f"{s.rfilename}:{sha}")
        if pairs:
            return hashlib.sha256("\n".join(sorted(pairs)).encode()).hexdigest()[:16]
    return None


def total_bytes(siblings: Iterable[Sibling]) -> int | None:
    sizes = [s.size for s in siblings]
    return None if any(sz is None for sz in sizes) else sum(sz for sz in sizes if sz)


def format_gb(n_bytes: int | None) -> str:
    return "?" if n_bytes is None else f"{n_bytes / 1e9:.2f}"


def format_params(n: int | None) -> str:
    return "?" if n is None else f"{n / 1e9:.2f}B"


def _gated_str(gated: object) -> str | None:
    if gated is None:
        return None
    if gated is False:
        return "no"
    return str(gated)


def _short_error(exc: BaseException) -> str:
    first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {first_line}"[:200]


def _card_license(card_data: object) -> str | None:
    if card_data is None:
        return None
    getter = getattr(card_data, "get", None)
    value = getter("license") if callable(getter) else None
    return None if value is None else str(value)


def _has_chat_template(
    api: HfApi, repo_id: str, revision: str, siblings: list[Sibling]
) -> bool | None:
    names = {s.rfilename for s in siblings}
    if names & CHAT_TEMPLATE_FILES:
        return True
    if "tokenizer_config.json" not in names:
        return None
    try:
        path = hf_hub_download(repo_id, "tokenizer_config.json", revision=revision, token=api.token)
    except (GatedRepoError, EntryNotFoundError, HfHubHTTPError):
        return None
    with open(path, encoding="utf-8") as fh:
        return bool(json.load(fh).get("chat_template"))


def _check_access(api: HfApi, report: RepoReport) -> None:
    """Downgrade status to gated_no_access when the current token cannot read a gated repo."""
    if report.gated in (None, "no"):
        return
    try:
        api.auth_check(report.repo_id, repo_type=report.repo_type)
    except GatedRepoError as exc:
        report.status = "gated_no_access"
        report.error = _short_error(exc)


def inspect_model(
    api: HfApi, repo_id: str, revision: str = "main", required: bool = True
) -> RepoReport:
    report = RepoReport(repo_id=repo_id, repo_type="model", revision=revision, required=required)
    try:
        info = api.model_info(repo_id, revision=revision, files_metadata=True)
    except RevisionNotFoundError as exc:
        report.status, report.error = "revision_missing", _short_error(exc)
        return report
    except RepositoryNotFoundError as exc:  # also raised for private repos without access
        report.status, report.error = "missing", _short_error(exc)
        return report
    except GatedRepoError as exc:
        report.status, report.error = "gated_no_access", _short_error(exc)
        return report
    except HfHubHTTPError as exc:
        report.status, report.error = "error", _short_error(exc)
        return report

    siblings: list[Sibling] = list(info.siblings or [])
    report.sha = info.sha
    report.last_modified = info.last_modified.isoformat() if info.last_modified else None
    report.gated = _gated_str(info.gated)
    report.license = _card_license(info.card_data)
    if info.safetensors is not None:
        report.n_params = info.safetensors.total
        report.param_dtypes = dict(info.safetensors.parameters)
    report.weight_bytes = weight_bytes(siblings)
    report.weights_fingerprint = weights_fingerprint(siblings)
    report.total_bytes = total_bytes(siblings)
    report.n_files = len(siblings)
    _check_access(api, report)
    if report.status == "ok":
        report.has_chat_template = _has_chat_template(api, repo_id, revision, siblings)
    return report


def inspect_dataset(
    api: HfApi, repo_id: str, revision: str = "main", required: bool = True
) -> RepoReport:
    report = RepoReport(repo_id=repo_id, repo_type="dataset", revision=revision, required=required)
    try:
        info = api.dataset_info(repo_id, revision=revision, files_metadata=True)
    except RevisionNotFoundError as exc:
        report.status, report.error = "revision_missing", _short_error(exc)
        return report
    except RepositoryNotFoundError as exc:
        report.status, report.error = "missing", _short_error(exc)
        return report
    except GatedRepoError as exc:
        report.status, report.error = "gated_no_access", _short_error(exc)
        return report
    except HfHubHTTPError as exc:
        report.status, report.error = "error", _short_error(exc)
        return report

    siblings: list[Sibling] = list(info.siblings or [])
    report.sha = info.sha
    report.last_modified = info.last_modified.isoformat() if info.last_modified else None
    report.gated = _gated_str(info.gated)
    report.license = _card_license(info.card_data)
    report.total_bytes = total_bytes(siblings)
    report.n_files = len(siblings)
    _check_access(api, report)
    return report


def list_branches(api: HfApi, repo_id: str) -> list[str]:
    return [b.name for b in api.list_repo_refs(repo_id).branches]


def discover_models(
    api: HfApi, search: str, author: str | None = None, limit: int = 100
) -> list[DiscoveryHit]:
    hits = api.list_models(search=search, author=author, limit=limit, full=True)
    return sorted(
        (
            DiscoveryHit(
                repo_id=m.id,
                last_modified=m.last_modified.isoformat() if m.last_modified else None,
                gated=_gated_str(m.gated),
            )
            for m in hits
        ),
        key=lambda h: h.repo_id,
    )


def discover_datasets(
    api: HfApi, search: str, author: str | None = None, limit: int = 50
) -> list[DiscoveryHit]:
    hits = api.list_datasets(search=search, author=author, limit=limit, full=True)
    return sorted(
        (
            DiscoveryHit(
                repo_id=d.id,
                last_modified=d.last_modified.isoformat() if d.last_modified else None,
                gated=_gated_str(d.gated),
            )
            for d in hits
        ),
        key=lambda h: h.repo_id,
    )
