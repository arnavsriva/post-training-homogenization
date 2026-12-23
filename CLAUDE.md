# CLAUDE.md: project brief and conventions

Re-read this file, the newest entries of `DECISIONS.md` and `OBSERVATIONS.md` at the start of
every session. The full original brief is condensed here; DECISIONS.md is the record of why.

## Paper

- Title (working): *Where Does the Diversity Go? Stage-wise Attribution of Homogenization in Open
  Post-Training Pipelines.* It is too close to Karouzos et al.'s title, and a replacement is
  PROPOSED in D-031.
- Venue: ACL 2027, special theme track "Homogenization and Knowledge Collapse in LLMs".
  ARR deadline 2027-01-04 AoE; author submits 2027-01-02. Short paper (4 pages) unless told "long".
- Inference-only. No training of any kind.

## Framing (D-031, adopted 2026-11-28)

Karouzos, Tan & Aletras (2026, arXiv 2604.16027) already did stage-wise attribution on Olmo 3 7B
(K = 16, T 0.6 / top_p 0.95). Cite them up front.

- **Contributions:** RQ3, RQ5 and RQ2. These are the gaps their paper leaves open (see
  `paper/related_work.md`).
- **Replication:** RQ1, on two lineages under one protocol.

## Research questions

- **RQ1 Stage attribution (replication)**: diversity lost at each transition, per domain (code,
  math, open-ended).
  - Olmo 3 Instruct: base -> Think-SFT warm start -> Instruct-SFT -> DPO -> RLVR (D-029,
    D-069). Its SFT step is two transitions: base -> Think-SFT and Think-SFT -> Instruct-SFT.
  - Tulu 3: base -> SFT -> DPO -> RLVR.
- **RQ2 Correct but homogeneous (contribution)**: among correct code/math answers, does RLVR
  reduce the number of distinct solution strategies, and does that predict a pass@k crossover
  against the parent? Test the crossover with Yang 2026's paired test.
- **RQ3 RL dynamics (contribution)**: diversity and token entropy across intermediate RLVR
  checkpoints (`step_XXX` branches of `allenai/Olmo-3-7B-Instruct`; `main` is step 450, see
  D-019).
- **RQ4 RL-Zero control**: does RL from base (`Olmo-3-7B-RL-Zero-Code/-Math`) homogenize like RL
  after SFT+DPO? Karouzos et al. already report RL-Zero, so making it a control inside RQ3 is
  PROPOSED (D-031).
- **RQ5 Model vs decoder (contribution)**: how much diversity temperature and min-p recover at
  each stage, and at what quality cost. This tests Karouzos et al.'s claim that collapse "cannot
  be addressed at inference time alone".

## Models (all verified on the Hub; ids and SHAs live in `configs/models.yaml`)

- Olmo 3 7B Instruct: `allenai/Olmo-3-1025-7B` -> `Olmo-3-7B-Think-SFT` (warm start, D-029) ->
  `Olmo-3-7B-Instruct-SFT` -> `-DPO` -> `Olmo-3-7B-Instruct`. Think-SFT reasons
  (`reasoning_chat`, D-070): native and deployed, A100 only (`min_gpu_memory_gb`), graded
  after `</think>`.
- RL-Zero: `allenai/Olmo-3-7B-RL-Zero-Code`, `-Math`, and Olmo 3.1 RL-Zero Code/Math (all run,
  D-072). RL-Zero-Mix is blocked: transformers 5.22.2 does not know its architecture.
- Tulu 3 8B: `meta-llama/Llama-3.1-8B` (gated) -> `allenai/Llama-3.1-Tulu-3-8B-SFT` -> `-DPO` ->
  `Llama-3.1-Tulu-3-8B`.
- Optional, budget permitting: the rest of the Think chain, `-Think-DPO` -> `Olmo-3-7B-Think`
  (Think-SFT itself is required and runs in `main.yaml`).
- CPU test model only: `Qwen/Qwen2.5-0.5B-Instruct`.

## Tasks and sampling

- EvalPlus HumanEval+ and MBPP+ (code, executed), MATH-500 (math, answer-checked), NoveltyBench
  (open-ended; `yimingzhang/novelty-bench`).
- k = 16 samples per prompt.
- Decoding configs: `native` = T 1.0, top_p 1.0. `deployed` = T 0.6, top_p 0.95 for every
  lineage (D-025; Tulu ships top_p 0.9). The RQ5 temperature x min-p grid comes on top of these.
- Prompt formats (D-036): chat checkpoints use their own chat template; base models use a fixed
  3-shot completion format (`base_fewshot`). The exemplars come from each task's data and are
  excluded from evaluation. `base_format_control: true` also runs a chat checkpoint in
  `base_fewshot`, as the format control.
- Entropy (D-038): renormalized top-20 entropy per token. Per-token arrays go in each shard's
  `.npz`; it is biased low (OBSERVATIONS 2026-12-01).
- Run: `python -m homog.generate --config configs/experiments/X.yaml [--model] [--task]
  [--decoding] [--limit N] [--keep-cache] [--dry-run]`. Usage and compute units are logged to
  `<output_root>/usage.jsonl`.
- Verify (CPU only, D-043): `python -m homog.verify --config X.yaml [--model] [--task]
  [--decoding] [--limit N] [--workers N] [--recompute] [--dry-run]` writes verdict shards to
  `<output_root>/verdicts/<run>/`, mirroring the generation units. Code runs against EvalPlus'
  published harnesses in sandboxed subprocesses (D-041); MATH-500 uses our extraction plus
  math-verify (D-042). Extraction failures are recorded apart from test failures.
  `scripts/summarize_verdicts.py` prints counts and pass@k with bootstrap CIs (D-044).
- Truncation (D-045, the author's Q-001 decision): truncated samples stay in pass@k (n fixed)
  and pass only with a complete answer before the cutoff, else `truncated_no_answer` (a fail,
  not an extraction failure). Base few-shot text is cut at its first stop sequence before
  grading. `scripts/status.py --config X.yaml` flags cells above 5% truncation and queues
  reruns of only the truncated prompts at 4096 new tokens to `<output_root>/reruns/<run>/`;
  `summarize_verdicts.py --rerun-dir` reports pass@k both ways. Every stage runs at
  `max_model_len` 6144, which fits such a rerun (D-072).
- Reasoning cutoff (D-078, the author's Q-015 decision): in the reasoning formats (raw_chat,
  reasoning_chat), a truncated sample cut off before its reasoning ended fails, even with a
  complete answer earlier in the reasoning. The reasoning ends at `</think>`. Without one, an
  input-opened block has not ended, undelimited RL-Zero code ends at its first fenced block,
  and undelimited math only with the response. Verdicts carry `cut_in_reasoning` and the
  lenient grade (`lenient_status`, last complete answer in the cut-off text).
  `summarize_verdicts.py --reasoning-cutoff` prints the counts and the paired lenient pass@k
  difference (appendix).
- Entry-point names (D-080, the author's Q-017 decision): code must use the exact entry-point
  name (EvalPlus). The sensitivity, reported once, regrades functions named like it up to case
  and underscores into `verdicts/<run>_name_tolerant/`. `homog.verify` runs it after the
  primary pass (`--name-tolerant` alone, `--skip-name-tolerant`);
  `summarize_verdicts.py --name-tolerant DIR` prints it.
- Diversity metrics (D-046 to D-053): `python -m homog.metrics --config X.yaml [--model]
  [--task] [--decoding] [--limit N] [--device auto] [--recompute] [--dry-run]`. It reads
  generations and verdicts (verify first) and writes one record per prompt to
  `<output_root>/metrics/<run>/`. Embeddings are cached in `<output_root>/embeddings/`.
  It then prints raw and length-controlled values (ANCOVA on log length, D-051) with paired
  bootstrap CIs; `scripts/summarize_metrics.py` reprints them.
  - Metrics: semantic (Vendi, cosine), lexical/template, NoveltyBench v1.0 classes, and
    strategy among correct solutions (AST hash and clusters for code, clusters for math).
  - Samples with no answer (blank graded text) are left out of the answer-level views, and each
    cell's share of them is reported (D-079, the author's Q-016 decision).
  - Settings and pinned embedders: `configs/metrics.yaml`.
  - Strategy thresholds are PROVISIONAL until the annotation study:
    `scripts/make_annotation_set.py` and `scripts/score_annotations.py` (Q-013).
- Prompts: one `Prompt(id, task, text, metadata)` type; dataset order and ids (D-040).
- Colab (D-055, D-074): `notebooks/run_colab.ipynb` drives a job queue on Drive
  (`<output_root>/queue/jobs_{todo,done,failed}.yaml`): one generate, verify and metrics job
  per model, run by `python -m homog.jobs run --resource gpu|cpu [--platform colab|modal]`.
  Run all resumes after a disconnect with no cell edits. T4s are refused (D-058).
  `notebooks/cpu_stage.ipynb` runs the CPU jobs on a CPU runtime. A task can override
  `max_new_tokens` (D-056).
  - Jobs are claimed with `O_EXCL` claim files in `queue/claims/` (heartbeat 3 min, stale
    after 20 min; `unlock JOB` breaks one). A job is done only once its manifests are
    complete. An A100 takes A100-only jobs first, then the largest; an L4 the smallest.
  - A second user sets only `DRIVE_ROOT` and their own Colab secrets. `python -m
    homog.jobs.preflight` checks the GPU, Drive writes and Llama 3.1 access before any claim.
    `RUNBOOK.md` is the procedure for them.
- Pilot (D-057): `configs/experiments/pilot.yaml` (Instruct-SFT vs Instruct, 40 prompts per
  task); results in OBSERVATIONS 2026-12-20. `scripts/pilot_report.py --config X` prints a
  run's results with CIs and projects the units of the `--project` experiments on L4 and A100
  from that run's throughput and lengths.
- Experiment set (D-062, D-072: the full scope). Configs in `configs/experiments/`:
  - `main` (run name `core`): Olmo base, Think-SFT, SFT, DPO and final; Tulu base, SFT, DPO and
    final; RL-Zero Code (Olmo 3 and 3.1) on the code tasks and Math on MATH-500; all prompts;
    native and deployed (RL-Zero native only).
  - Equal budgets for every stage (D-072): 2048 new tokens on code and NoveltyBench, 4096 on
    MATH-500, `max_model_len` 6144.
  - `rl_trajectory`: DPO (step 0), `step_250/150/400/050/300/200` (D-065) and final; native;
    150 prompts per task.
  - `decoding_sweep`: Olmo final, SFT, DPO and base at T 0.6, 0.8, 1.0 and 1.2, plus min-p 0.1
    at T 1.5; the same 150.
  - `think` (optional): Think-DPO and Think (Think-SFT's samples are core's).
- `configs/queue.yaml` orders them by platform (`seed --plan --prune`; D-072):
  - **Modal** ($100 cap): Tulu core native, RL-Zero, RL trajectory, decoding sweep, then Tulu
    deployed if it fits under the cap.
  - **Colab Pro+** (600 units): Olmo core native (5 stages), Olmo deployed, the Think chain,
    then any job Modal handed over.
  - The trajectory's DPO and final points and the sweep's T 1.0 cells are pending-copy jobs,
    filled from Colab's Olmo core. No Colab job depends on a Modal job.
- Modal (D-075): `modal_app.py` runs each Modal job in its own container (H100, fallback
  A100-80GB) with the image pinned like Colab (Python 3.12, `requirements-colab.txt`). It uses
  the Volumes `homog-outputs` (the Drive layout) and `homog-models` (the HF cache) and the
  secret `huggingface-secret`. Every call is metered on the Volume (`modal/ledger/`), and a job
  is admitted only if every allowance still fits under the cap; rejected or failing jobs go
  to Colab.
  - `modal run modal_app.py::plan` (spends nothing), `::check` (pins, token, Llama access),
    `::test` (Tulu SFT, 5 prompts, into the `test.root` of `configs/modal.yaml`; a rerun needs a
    new root), `modal deploy modal_app.py` then
    `::launch` (refused unless `check` passes).
  - The modal CLI lives in its own environment (`requirements-modal.txt`, `$HOMOG_MODAL_BIN`).
- Results in three copies (D-076): the Modal Volume (the complete set; never overwritten or
  deleted by a script), Drive (working copy), and the laptop (`results/<run>/`,
  `backups/`).
  - `scripts/sync_results.py --modal-to-drive | --drive-to-modal`, `pull_results.py`,
    `check_copies.py` and `snapshot.py`. The Colab notebook pushes to Modal at the end of
    every session.
  - Records carry `platform` and `gpu_name` (D-073).
- Model entries can restrict decoders (`decoders:`, D-060) and tasks (`tasks:`, D-064).
- Samples already drawn by another run are copied by a CPU job (`reuse:`, D-063).
- RL-Zero uses `raw_chat`: the raw task text in its own template, graded after the last
  `</think>` (D-064). Olmo 3 RL-Zero Code instead sets `answer_rule: whole_text_last_answer`
  (D-077): its template opens a `<think>` it was not trained on, so it is graded on the whole
  text by its last complete code block (`verify --answer-rule` regrades either way). Think-SFT and the Think chain use `reasoning_chat`: the chat
  instruction with no assistant prefix or stops, graded after `</think>` (D-070). A model
  entry can set its own `max_new_tokens` per task, `max_model_len` and `min_gpu_memory_gb`;
  since D-072 only `min_gpu_memory_gb` is used (budgets are equal across stages).
- Diversity in reasoning cells (D-070): answer-level metrics read the text after `</think>`;
  `token_entropy` and the appendix `full_*` metrics read the whole output.
- Verification, copies, checks and metrics run on a CPU runtime, not in the GPU session
  (`CPU_STAGES_HERE`).
- Sanity checks (D-066): `python -m homog.checks` after each model's verify, against the card
  numbers in `configs/checks.yaml`. Exit 3 stops the lineage in `queue/stops.yaml`;
  `python -m homog.jobs unstop LINEAGE` releases it.
- Budget (D-067, D-075): `scripts/status.py [--plan configs/queue.yaml] [--used U]
  [--modal-live]` prints jobs per platform (done, pending, pending-copy, claimed), Colab units
  used and projected with GPU hours and a finish date, Modal dollars spent, committed and
  projected, and loud warnings: past `budget_units`, the Modal cap, failed Modal jobs, or the
  Modal share unfinished 36 h after launch.
- The whole queue runs on CPU with the tiny model: `python -m homog.jobs smoke --plan
  configs/queue.yaml --limit 2` (D-068).
- RQ1 (D-071): `python scripts/rq1_report.py --config configs/experiments/main.yaml
  [--figure-metric M]` prints per-stage values and per-transition changes per domain, with
  paired CIs. It writes CSVs and the figure to `<output_root>/analysis/rq1/<decoder>/`. The
  chains are `chain:` in `models.yaml`.

## Compute constraints (hard)

- GPU work on two platforms (D-072): Colab Pro+ (single GPU, L4 24 GB or A100 40 GB, 600
  compute units) and Modal (H100, fallback A100-80GB, hard cap $100). Each lineage stays on one
  platform, except the RL trajectory and the decoding sweep.
- Colab sessions die without warning: every job is resumable and idempotent, writes incremental
  shards to Google Drive, and skips finished work on restart.
- Local development machine has no GPU. Everything has a CPU path tested with
  `Qwen/Qwen2.5-0.5B-Instruct` through the transformers fallback backend.
- 7-8B models in bf16 on vLLM, `max_model_len` 6144 (D-072), one model loaded at a time.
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

- Python 3.11, `src/` layout, package `homog`. Exact pins in `requirements-verify.txt` (CPU
  stack), `requirements.txt` (includes it; local and Colab) and `requirements-colab.txt` (adds
  vLLM). Add a dependency only with a pinned version.
- Small typed modules with one job each; pure functions, with I/O at the edges. Prefer
  `dataclass`/pydantic models over loose dicts at module boundaries.
- `ruff check .` and `ruff format .` clean (line length 100); `pytest` green before handing over.
  Tests run offline on CPU; tests needing the Hub are marked `@pytest.mark.network`.
- Config-driven: one YAML per experiment in `configs/experiments/`; lineages, revisions and
  per-stage prompt format only in `configs/models.yaml`; datasets in `configs/datasets.yaml`;
  named decoders in `configs/decoding.yaml` (every sampling parameter explicit, D-033); prompt
  templates in `configs/prompts.yaml` (D-032, D-036); compute-unit rates in
  `configs/compute.yaml` (with the budget and the pilot prior); verifier settings in
  `configs/verify.yaml`; metric settings and embedders in `configs/metrics.yaml`; card
  references and check thresholds in `configs/checks.yaml`; the queue's order in
  `configs/queue.yaml`. No hard-coded paths:
  output root comes from config or the `HOMOG_OUTPUT_ROOT` environment variable (Drive on
  Colab).
- Seeds fixed in config and logged in every record.
- Resumability: deterministic shard keys, atomic writes (write temp file, then rename), skip a
  unit of work if its shard is complete (listed in the unit's `manifest.json`, D-039).
  Re-running a finished job is a no-op.
- Every generation record stores: `model_id`, `revision` (requested) and `resolved_sha`,
  `lineage`, `stage`, `task`, `prompt_id`, `sample_idx`, decoding config (name and all sampling
  parameters), `seed`, `text`, `n_tokens`, `finish_reason`, entropy summary, timing, backend and
  library versions.
- Scripts in `scripts/` are thin CLIs over `homog` modules; notebooks in `notebooks/` only call
  scripts or `homog` functions (no logic that isn't in the package).
- Before spending GPU time on a new checkpoint or prompt format, render its inputs with
  `scripts/preview_inputs.py` and read them.

## Layout

```
configs/      models.yaml, datasets.yaml, decoding.yaml, prompts.yaml, compute.yaml,
              verify.yaml, metrics.yaml, checks.yaml, queue.yaml, experiments/*.yaml
src/homog/    models/ generate/ tasks/ verify/ metrics/ checks/ analysis/ jobs/ modal_share/
              sync/
scripts/      CLIs: verify_hub, generate (= python -m homog.generate), preview_inputs,
              summarize_run, verify (= python -m homog.verify), summarize_verdicts, status,
              metrics (= python -m homog.metrics), summarize_metrics, make_annotation_set,
              score_annotations, calibrate_strategy_thresholds, jobs (= python -m homog.jobs),
              pilot_report, rq1_report, sync_results, pull_results, check_copies, snapshot
modal_app.py  the Modal share (D-075); RUNBOOK.md: the Colab procedure for a second user
notebooks/    Colab runners: run_colab (driver), cpu_stage; older per-stage runners
tests/        offline pytest suite
paper/        related_work.md, drafts
outputs/      local scratch (gitignored); real shards live on the Modal Volume and Drive
results/      local copies of runs; backups/: snapshot zips (both gitignored)
```
