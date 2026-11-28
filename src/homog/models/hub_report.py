"""Render Hub inspection results as Markdown (pasted into DECISIONS.md) and JSON."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from homog.models.hub import DiscoveryHit, RepoReport, format_gb, format_params


@dataclass
class CheckpointSeriesReport:
    lineage: str
    model_id: str
    branch_pattern: str
    all_branches: list[str]
    detailed: bool = True  # False: branches were listed but not queried one by one
    checkpoints: list[RepoReport] = field(default_factory=list)
    main_matches: str | None = None  # step branch whose weights equal main's, if any
    main_fingerprint: str | None = None


@dataclass
class DiscoveryReport:
    kind: str  # "model" or "dataset"
    search: str
    author: str | None
    note: str
    hits: list[DiscoveryHit]


@dataclass
class HubReport:
    generated_at: str
    hub_library_version: str
    token_present: bool
    models: list[RepoReport]
    checkpoint_series: list[CheckpointSeriesReport]
    datasets: list[RepoReport]
    discovery: list[DiscoveryReport]

    def failures(self) -> list[RepoReport]:
        """Required repos that are not usable with the current token."""
        repos = [*self.models, *self.datasets]
        repos += [c for s in self.checkpoint_series for c in s.checkpoints]
        return [r for r in repos if r.required and r.status != "ok"]

    def to_json_dict(self) -> dict[str, object]:
        return asdict(self)


def _cell(value: object) -> str:
    return "-" if value is None else str(value).replace("|", "\\|")


def _sha(sha: str | None) -> str:
    return "-" if sha is None else f"`{sha[:12]}`"


def _date(iso: str | None) -> str:
    return "-" if iso is None else iso[:10]


def _access(r: RepoReport) -> str:
    if r.status == "gated_no_access":
        return f"gated ({r.gated}), NO ACCESS"
    if r.gated not in (None, "no"):
        return f"gated ({r.gated}), access ok"
    return "open"


def _template(r: RepoReport) -> str:
    return {True: "yes", False: "no", None: "?"}[r.has_chat_template]


def render_models(models: list[RepoReport]) -> list[str]:
    lines = [
        "| repo | used as | status | sha | params | weights GB | access | license"
        " | chat template | last modified |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in models:
        status = r.status if r.status == "ok" else f"**{r.status}**"
        lines.append(
            f"| `{r.repo_id}`@{r.revision} | {', '.join(r.roles)} | {status} | {_sha(r.sha)}"
            f" | {format_params(r.n_params)} | {format_gb(r.weight_bytes)} | {_access(r)}"
            f" | {_cell(r.license)} | {_template(r)} | {_date(r.last_modified)} |"
        )
    errors = [r for r in models if r.error]
    if errors:
        lines.append("")
        lines += [f"- `{r.repo_id}`: {r.error}" for r in errors]
    return lines


def render_series(series: CheckpointSeriesReport) -> list[str]:
    steps = [c.revision for c in series.checkpoints]
    if not series.detailed:
        span = f"`{steps[0]}` .. `{steps[-1]}`" if steps else "none"
        other = sorted(set(series.all_branches) - set(steps))
        return [
            f"- `{series.model_id}` ({series.lineage}): {len(steps)} checkpoint branches,"
            f" {span}; other branches: {', '.join(f'`{b}`' for b in other) or 'none'}.",
            f"  Steps: {', '.join(steps)}",
        ]
    lines = [
        f"Checkpoints for `{series.model_id}` ({series.lineage}),"
        f" branch pattern `{series.branch_pattern}`.",
        f"All branches on the repo: {', '.join(f'`{b}`' for b in series.all_branches)}.",
        f"Matching checkpoint branches: {len(series.checkpoints)}.",
        "`main` weights equal a step branch: "
        + (f"yes, `{series.main_matches}`." if series.main_matches else "**no** (none of them)."),
        "",
        "| branch | status | sha | params | weights GB | weights fingerprint | last modified |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in series.checkpoints:
        lines.append(
            f"| `{r.revision}` | {r.status} | {_sha(r.sha)} | {format_params(r.n_params)}"
            f" | {format_gb(r.weight_bytes)} | `{_cell(r.weights_fingerprint)}`"
            f" | {_date(r.last_modified)} |"
        )
    lines.append(f"| `main` | - | - | - | - | `{_cell(series.main_fingerprint)}` | - |")
    return lines


def render_datasets(datasets: list[RepoReport]) -> list[str]:
    lines = [
        "| dataset | task | status | sha | files | size GB | access | license | last modified |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in datasets:
        status = r.status if r.status == "ok" else f"**{r.status}**"
        lines.append(
            f"| `{r.repo_id}` | {', '.join(r.roles)} | {status} | {_sha(r.sha)}"
            f" | {_cell(r.n_files)} | {format_gb(r.total_bytes)} | {_access(r)}"
            f" | {_cell(r.license)} | {_date(r.last_modified)} |"
        )
    return lines


def render_discovery(d: DiscoveryReport) -> list[str]:
    scope = f"author=`{d.author}`, " if d.author else ""
    head = f"- {d.kind} search {scope}query=`{d.search}` ({d.note}): {len(d.hits)} hit(s)"
    return [head] + [
        f"  - `{h.repo_id}` (modified {_date(h.last_modified)}, gated: {_cell(h.gated)})"
        for h in d.hits
    ]


def render_markdown(report: HubReport) -> str:
    lines = [
        f"Generated {report.generated_at} by `scripts/verify_hub.py`"
        f" (huggingface_hub {report.hub_library_version}; HF token present:"
        f" {'yes' if report.token_present else 'no'}). Weights GB = sum of weight files"
        " on that revision, in 1e9 bytes. Params from the Hub's safetensors metadata.",
        "",
        "**Stage checkpoints**",
        "",
        *render_models(report.models),
        "",
    ]
    detailed = [s for s in report.checkpoint_series if s.detailed]
    listed = [s for s in report.checkpoint_series if not s.detailed]
    for series in detailed:
        lines += ["**Intermediate RL checkpoints (queried)**", "", *render_series(series), ""]
    if listed:
        lines += ["**Other RL checkpoint series (listed only)**", ""]
        for series in listed:
            lines += render_series(series)
        lines.append("")
    lines += ["**Datasets**", "", *render_datasets(report.datasets), ""]
    lines += ["**Discovery searches** (reported only; nothing here is used until reviewed)", ""]
    for d in report.discovery:
        lines += render_discovery(d)
    failures = report.failures()
    lines += [
        "",
        "**Result:** "
        + (
            "all required repos are reachable with the current token."
            if not failures
            else "NOT usable: " + ", ".join(f"`{r.repo_id}` ({r.status})" for r in failures)
        ),
    ]
    return "\n".join(lines) + "\n"
