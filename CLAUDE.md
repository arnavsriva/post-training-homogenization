# CLAUDE.md: project brief and conventions

Re-read this file, the newest entries of `DECISIONS.md` and `OBSERVATIONS.md` at the start of
every session. The full original brief is condensed here; DECISIONS.md is the record of why.

## Paper

- Title (working): *Where Does the Diversity Go? Stage-wise Attribution of Homogenization in Open
  Post-Training Pipelines.*
- Venue: ACL 2027, special theme track "Homogenization and Knowledge Collapse in LLMs".
  ARR deadline 2027-01-04 AoE; author submits 2027-01-02. Short paper (4 pages) unless told "long".
- Inference-only. No training of any kind.

## Research questions

- **RQ1 Stage attribution**: diversity lost at each transition base -> SFT -> DPO -> RLVR, per
  domain (code, math, open-ended).
- **RQ2 Correct but homogeneous**: among correct code/math answers, does RLVR reduce the number of
  distinct solution strategies, and does that predict the pass@k crossover vs the parent?
- **RQ3 RL dynamics**: diversity and token entropy across intermediate RLVR checkpoints
  (`step_XXX` branches of `allenai/Olmo-3-7B-Instruct`; `main` is step 450, see D-019).
- **RQ4 RL-Zero control**: does RL from base (`Olmo-3-7B-RL-Zero-Code/-Math`) homogenize like RL
  after SFT+DPO?
- **RQ5 Model vs decoder**: how much diversity temperature/min-p recover at each stage, and at
  what quality cost.

## Models (all verified on the Hub; ids and SHAs live in `configs/models.yaml`)

- Olmo 3 7B Instruct: `allenai/Olmo-3-1025-7B` -> `Olmo-3-7B-Instruct-SFT` -> `-DPO` ->
  `Olmo-3-7B-Instruct`.
- RL-Zero: `allenai/Olmo-3-7B-RL-Zero-Code`, `-Math`. Optional: Olmo 3.1 RL-Zero Code/Math,
  RL-Zero-Mix.
- Tulu 3 8B: `meta-llama/Llama-3.1-8B` (gated) -> `allenai/Llama-3.1-Tulu-3-8B-SFT` -> `-DPO` ->
  `Llama-3.1-Tulu-3-8B`.
- Optional, budget permitting: `allenai/Olmo-3-7B-Think-SFT` -> `-Think-DPO` -> `Olmo-3-7B-Think`.
- CPU test model only: `Qwen/Qwen2.5-0.5B-Instruct`.

## Tasks and sampling

- EvalPlus HumanEval+ and MBPP+ (code, executed), MATH-500 (math, answer-checked), NoveltyBench
  (open-ended; `yimingzhang/novelty-bench`).
- k = 16 samples per prompt.
- Decoding configs: `native` = T 1.0, top_p 1.0. `deployed` = T 0.6, top_p 0.95.

## Compute constraints (hard)

- All GPU work on Google Colab Pro, single GPU (usually L4 24 GB, sometimes A100 40 GB),
  about 100 compute units per month. Modal is emergency-only.
- Colab sessions die without warning: every job is resumable and idempotent, writes incremental
  shards to Google Drive, and skips finished work on restart.
- Local development machine has no GPU. Everything has a CPU path tested with
  `Qwen/Qwen2.5-0.5B-Instruct` through the transformers fallback backend.
- 7-8B models in bf16 on vLLM, `max_model_len` 4096, one model loaded at a time.
  **Never quantize**: it changes the sampling distribution we measure.

## Working rules

- **Never run `git commit` or `git push`.** The author commits and pushes. At the end of every
  task, give the exact git commands and a commit message.
- Record every design decision in `DECISIONS.md`: dated, with the rejected alternative and why.
  Record results and surprises in `OBSERVATIONS.md`.
- Never invent results, citations, dataset names or repo ids. If something can't be verified, say
  so and mark it UNVERIFIED.
- Verify any new Hub repo or revision with `scripts/verify_hub.py` before using it.

## Coding conventions

- Python 3.11, `src/` layout, package `homog`. Exact pins in `requirements.txt` (local and Colab)
  and `requirements-colab.txt` (adds vLLM). Add a dependency only with a pinned version.
- Small typed modules with one job each; pure functions, with I/O at the edges. Prefer
  `dataclass`/pydantic models over loose dicts at module boundaries.
- `ruff check .` and `ruff format .` clean (line length 100); `pytest` green before handing over.
  Tests run offline on CPU; tests needing the Hub are marked `@pytest.mark.network`.
- Config-driven: one YAML per experiment in `configs/experiments/`; lineages and revisions only in
  `configs/models.yaml`; datasets in `configs/datasets.yaml`. No hard-coded paths: output root
  comes from config or the `HOMOG_OUTPUT_ROOT` environment variable (Drive on Colab).
- Seeds fixed in config and logged in every record.
- Resumability: deterministic shard keys, atomic writes (write temp file, then rename), skip a
  unit of work if its shard is complete. Re-running a finished job is a no-op.
- Every generation record stores: `model_id`, `revision` (requested) and `resolved_sha`,
  `lineage`, `stage`, `task`, `prompt_id`, `sample_idx`, decoding config (name and all sampling
  parameters), `seed`, `text`, `n_tokens`, `finish_reason`, entropy summary, timing, backend and
  library versions.
- Scripts in `scripts/` are thin CLIs over `homog` modules; notebooks in `notebooks/` only call
  scripts or `homog` functions (no logic that isn't in the package).

## Layout

```
configs/      models.yaml, datasets.yaml, experiments/*.yaml
src/homog/    models/ generate/ tasks/ verify/ metrics/ analysis/
scripts/      CLIs (verify_hub.py, ...)
notebooks/    Colab runners
tests/        offline pytest suite
paper/        related_work.md, drafts
outputs/      local scratch (gitignored); real shards live on Drive
```
