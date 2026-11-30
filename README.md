# Where Does the Diversity Go?

Stage-wise attribution of homogenization in open post-training pipelines (ACL 2027, theme track
"Homogenization and Knowledge Collapse in LLMs"). Inference-only: we sample public checkpoints of
the Olmo 3 and Tulu 3 pipelines and measure where output diversity is lost.

> **Status (2026-11-30):** the repo scaffold and Hub verification are done. Karouzos et al. (2026,
> arXiv 2604.16027) already did stage-wise attribution on Olmo 3 7B. The paper is reframed around
> the gaps they leave: RL dynamics on step checkpoints, per-stage decoder recovery, and the
> correct-strategy -> pass@k crossover link. Stage attribution becomes a replication on Olmo 3 and
> Tulu 3 (`DECISIONS.md` D-031). The generation pipeline is built and tested on CPU (D-032 to
> D-035); the first Colab throughput run is next (Q-009).

## Layout

```
CLAUDE.md            project brief + coding conventions (read first)
DECISIONS.md         every design decision, dated, with rejected alternatives; Hub snapshot
OBSERVATIONS.md      results and surprises
configs/             models.yaml (lineages, pinned SHAs), datasets.yaml, decoding.yaml,
                     prompts.yaml, experiments/
src/homog/           models/ generate/ tasks/ verify/ metrics/ analysis/
scripts/             thin CLIs (verify_hub, generate, preview_inputs, summarize_run)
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

## Generate samples

Experiments are YAML files in `configs/experiments/`. Models, datasets, decoders and prompt
formats come from `configs/models.yaml`, `datasets.yaml`, `decoding.yaml` and `prompts.yaml`.
Runs resume: complete shards are skipped, so re-running a finished experiment does nothing.

CPU smoke test (transformers backend, Qwen2.5-0.5B-Instruct):

```bash
.venv/bin/python scripts/generate.py --experiment configs/experiments/smoke_cpu.yaml --output-root outputs/generations
```

Check the exact model inputs of an experiment without loading weights (tokenizers only):

```bash
.venv/bin/python scripts/preview_inputs.py --experiment configs/experiments/throughput_olmo_instruct.yaml --out outputs/preview
```

Summarize a run (output lengths, truncation rate, tokens/s):

```bash
.venv/bin/python scripts/summarize_run.py --experiment-dir outputs/generations/smoke_cpu
```

On Colab, open `notebooks/colab_generate.ipynb`. It mounts Drive, installs
`requirements-colab.txt`, sets `HOMOG_OUTPUT_ROOT` and runs the same scripts. The real CPU
model test is opt-in: `.venv/bin/pytest -m network`.

## Check the Hub

Verifies every repo and revision in `configs/models.yaml` and `configs/datasets.yaml`. It is
read-only and downloads no weights; gated repos (Llama 3.1) need an HF token with access.

```bash
.venv/bin/python scripts/verify_hub.py --out-md outputs/hub/verify_hub.md --out-json outputs/hub/verify_hub.json
```
