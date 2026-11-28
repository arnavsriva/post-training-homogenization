# Where Does the Diversity Go?

Stage-wise attribution of homogenization in open post-training pipelines (ACL 2027, theme track
"Homogenization and Knowledge Collapse in LLMs"). Inference-only: we sample public checkpoints of
the Olmo 3 and Tulu 3 pipelines and measure where output diversity is lost.

> **Status (2026-11-28):** repo scaffold and Hub verification are done. The prior-work check found
> overlapping work (Karouzos et al. 2026, arXiv 2604.16027). The research questions are on hold
> until the author decides on a reframing; see `DECISIONS.md` D-030 and `paper/related_work.md`.

## Layout

```
CLAUDE.md            project brief + coding conventions (read first)
DECISIONS.md         every design decision, dated, with rejected alternatives; Hub snapshot
OBSERVATIONS.md      results and surprises
configs/             models.yaml (lineages, pinned SHAs), datasets.yaml, experiments/
src/homog/           models/ generate/ tasks/ verify/ metrics/ analysis/
scripts/             thin CLIs (verify_hub.py)
notebooks/           Colab runners
tests/               offline pytest suite
paper/               related_work.md, drafts
```

## Local setup (CPU, Python 3.11)

```bash
uv venv --python 3.11 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt -e .
```

```bash
.venv/bin/pytest && .venv/bin/ruff check . && .venv/bin/ruff format --check .
```

## Colab setup (GPU)

Install `requirements-colab.txt` (core pins plus `vllm==0.34.0`) and point `HOMOG_OUTPUT_ROOT`
at a Google Drive folder. vLLM's compatibility with Colab's current CUDA/Python is not yet
verified (D-022).

## Check the Hub

Verifies every repo and revision in `configs/models.yaml` and `configs/datasets.yaml`. It is
read-only and downloads no weights; gated repos (Llama 3.1) need an HF token with access.

```bash
.venv/bin/python scripts/verify_hub.py --out-md outputs/hub/verify_hub.md --out-json outputs/hub/verify_hub.json
```
