# Where Does the Diversity Go?

Stage-wise attribution of homogenization in open post-training pipelines (ACL 2027, theme track
"Homogenization and Knowledge Collapse in LLMs"). Inference-only: we sample public checkpoints of
the Olmo 3 and Tulu 3 pipelines and measure where output diversity is lost.

> **Status (2026-12-01):** the repo scaffold and Hub verification are done. Karouzos et al. (2026,
> arXiv 2604.16027) already did stage-wise attribution on Olmo 3 7B. The paper is reframed around
> the gaps they leave: RL dynamics on step checkpoints, per-stage decoder recovery, and the
> correct-strategy -> pass@k crossover link. Stage attribution becomes a replication on Olmo 3 and
> Tulu 3 (`DECISIONS.md` D-031). The generation engine is built and tested on CPU (D-032 to
> D-039); the first Colab throughput run is next (Q-009).

## Layout

```
CLAUDE.md            project brief + coding conventions (read first)
DECISIONS.md         every design decision, dated, with rejected alternatives; Hub snapshot
OBSERVATIONS.md      results and surprises
RUNBOOK.md           how to run the Colab share (for a second user) and where results live
modal_app.py         the Modal share: image, Volumes, metered jobs under a $100 cap (D-075)
configs/             models.yaml (lineages, pinned SHAs), datasets.yaml, decoding.yaml,
                     prompts.yaml, compute.yaml, verify.yaml, metrics.yaml, experiments/
src/homog/           models/ generate/ tasks/ verify/ metrics/ checks/ analysis/ jobs/
                     modal_share/ sync/
scripts/             thin CLIs (verify_hub, generate, preview_inputs, summarize_run,
                     verify, summarize_verdicts, status, metrics, summarize_metrics,
                     make_annotation_set, score_annotations, calibrate_strategy_thresholds,
                     jobs, pilot_report, rq1_report, sync_results, pull_results,
                     check_copies, snapshot)
notebooks/           Colab runners: run_colab (GPU driver), cpu_stage (CPU runtime)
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
verified (D-022). Verification needs only `requirements-verify.txt` (no torch, no vLLM), so it
runs on a CPU runtime (`notebooks/colab_verify.ipynb`).

### The job queue (D-055)

`notebooks/run_colab.ipynb` is the driver: **Run all** in every session, new or after a
disconnect, with no cell edits. It refuses a T4, mounts Drive, clones or pulls the repo
(`GITHUB_TOKEN` from Colab secrets for a private repo, never printed), installs the pins, reads
`HF_TOKEN`, queues the plan `configs/queue.yaml` in its order, runs the GPU jobs, then prints
the budget status and the report on `REPORT_CONFIG`. Copies, verification, the sanity checks
and metrics run in `notebooks/cpu_stage.ipynb` on a CPU runtime, alongside (D-059;
`CPU_STAGES_HERE = True` runs them in the GPU session instead).

The plan (D-062, reordered by D-069) runs paper-critical results first:
1. Olmo core native (`main.yaml`, whose run is named `core`): base, Think-SFT, Instruct-SFT,
   Instruct-DPO, Instruct;
2. Tulu core native;
3. RL-Zero;
4. the RL trajectory (`rl_trajectory.yaml`, RQ3);
5. the decoding sweep (`decoding_sweep.yaml`, RQ5);
6. the deployed decoder on the core grid (without Think-SFT);
7. the Think chain (`think.yaml`, optional).

Think-SFT reasons in a `<think>` block (`reasoning_chat`, D-070): 4096 new tokens on MATH-500
and 2048 elsewhere, `max_model_len` 5120, graded after `</think>`. Its generation job needs an
A100; an L4 session leaves it for an A100 session and runs the rest.

Samples another run already drew are copied by a CPU job instead of regenerated (D-063). A
sanity check after each model compares pass@1 with the model card and checks the empty,
truncated and extraction-failure rates. A failed check stops that lineage until
`unstop` (D-066).

The queue is `OUTPUT_ROOT/queue/jobs_todo.yaml`, `jobs_done.yaml`, `jobs_failed.yaml` (with
the error and the log tail) and `stops.yaml`. Logs are in `queue/logs/`.

```bash
python -m homog.jobs seed --plan configs/queue.yaml [--group NAME] [--prune]
python -m homog.jobs status
python -m homog.jobs run --resource gpu     # generation, one model per job
python -m homog.jobs run --resource cpu     # copies, verification, checks, then metrics
python -m homog.jobs retry                  # failed jobs back to the front of todo
python -m homog.jobs unstop LINEAGE         # release a lineage a failed check stopped
python scripts/status.py --plan configs/queue.yaml [--used UNITS]   # budget status (D-067)
python scripts/pilot_report.py --config configs/experiments/main.yaml
python scripts/rq1_report.py --config configs/experiments/main.yaml  # RQ1 tables + figure (D-071)
```

The whole queue runs on CPU with the tiny model (D-068):

```bash
python -m homog.jobs smoke --plan configs/queue.yaml --dir outputs/smoke_queue --limit 2
python -m homog.jobs --output-root outputs/smoke_queue/out run --resource cpu
```

## Generate samples

Experiments are YAML files in `configs/experiments/`. Models, datasets, decoders and prompt
formats come from `configs/models.yaml`, `datasets.yaml`, `decoding.yaml` and `prompts.yaml`.
Chat checkpoints use their own chat template; base models use a fixed 3-shot completion format,
and `base_format_control: true` on a model entry also runs a chat checkpoint in that format
(D-036).

```bash
.venv/bin/python -m homog.generate --config configs/experiments/smoke_cpu.yaml --output-root outputs/generations
```

Optional, repeatable filters: `--model` (`<repo>@<rev>` as `--dry-run` prints it, or
`lineage/stage`), `--task`, `--decoding`; `--limit N` runs the first N prompts per task, and a
later full run extends the same shards. `--dry-run` lists pending shards without loading
anything. Runs resume: complete shards are skipped, so re-running a finished experiment does
nothing. Each model's HF cache is deleted after its jobs finish unless `--keep-cache` is given
(or `keep_hf_cache: true` in the YAML).

Output, under `<output_root>/<run name>/<model>@<rev>[~format]/<task>/<decoder>/`:
`shard_0000.jsonl` (one record per sample, 50 prompts per shard), `shard_0000.npz` (per-token
entropy arrays, float16) and `manifest.json` (settings fingerprint and the completed shards).
Throughput, GPU and estimated Colab compute units are appended to `<output_root>/usage.jsonl`
(rates in `configs/compute.yaml`).

Check the exact model inputs of an experiment without loading weights (tokenizers only):

```bash
.venv/bin/python scripts/preview_inputs.py --experiment configs/experiments/throughput_olmo_instruct.yaml --out outputs/preview
```

Summarize a run (output lengths, truncation rate, tokens/s):

```bash
.venv/bin/python scripts/summarize_run.py --experiment-dir outputs/generations/smoke_cpu
```

On Colab, open `notebooks/colab_generate.ipynb`. It mounts Drive, installs
`requirements-colab.txt`, sets `HOMOG_OUTPUT_ROOT` and runs the same CLI. The real CPU model
tests (Qwen end to end, and a run killed midway and resumed) and the verifier tests on the
real datasets (every reference solution passes its harness, every MATH-500 reference solution
verifies) are opt-in:

```bash
.venv/bin/pytest -m network
```

## Verify samples

Code samples (HumanEval+, MBPP+) run against EvalPlus' tests in sandboxed subprocesses; MATH-500
answers are extracted and checked with math-verify; NoveltyBench is not verified (Q-004).
Settings are in `configs/verify.yaml` (D-041 to D-045).

```bash
.venv/bin/python -m homog.verify --config configs/experiments/smoke_cpu.yaml --output-root outputs/generations
```

Same filters as generation (`--model`, `--task`, `--decoding`, `--limit N`), plus `--workers N`
(default: all cores), `--dry-run` and `--recompute` (redo units verified with other settings).
Verdicts go to `<output_root>/verdicts/<run name>/`, mirroring the generation units: verdict
shard i judges generation shard i, sample by sample, and resumes the same way. Each verdict
has a `status` (pass, fail, extraction_failed) and an `outcome` (wrong_answer, runtime_error,
timeout, memory, crashed, checker_error, truncated_no_answer; or no_code, syntax_error,
missing_entry_point, no_answer), plus `truncated`, the extracted program or answer, and whether
the task's reference solution passed on this machine. Counts with the truncation rate, and
pass@k (unbiased estimator, bootstrap 95% CIs over prompts):

```bash
.venv/bin/python scripts/summarize_verdicts.py --verdict-dir outputs/generations/verdicts/smoke_cpu --ks 1 4
```

### Truncation (D-045)

Truncated samples (cut off at the token budget) stay in pass@k and are graded as they are: they
pass only with a complete answer before the cutoff, and otherwise fail as `truncated_no_answer`,
never as an extraction failure. Base few-shot outputs are first cut at their first stop
sequence; a sample cut there is not truncated. `status.py` prints each cell's truncation rate
from the generation shards, flags cells above 5%, and queues a rerun of only their truncated
prompts at 4096 new tokens, as configs under `<output_root>/reruns/<run>/`:

```bash
.venv/bin/python scripts/status.py --config configs/experiments/smoke_cpu.yaml --output-root outputs/generations
```

Generate and verify each queued config like any experiment (it writes the run `<run>_rerun`),
then print pass@k with the reruns swapped in, next to the original:

```bash
.venv/bin/python scripts/summarize_verdicts.py --verdict-dir outputs/generations/verdicts/smoke_cpu --rerun-dir outputs/generations/verdicts/smoke_cpu_rerun
```

## Diversity metrics

After verification, compute every diversity metric (D-046 to D-053) per prompt:
- semantic: Vendi and mean cosine distance;
- open-ended lexical and template: distinct-n, Self-BLEU, compression ratios, POS 6-grams;
- NoveltyBench v1.0 distinct classes;
- strategy diversity among correct solutions: normalized-AST hashes and embedding clusters
  for code, clusters of the answer-stripped reasoning for math.

It loads three small models from the Hub (UniXcoder, GTE-ModernBERT, a DeBERTa classifier; about
2.5 GB, float32), caches embeddings under `<output_root>/embeddings/`, and prints each metric
raw and length-controlled with paired bootstrap CIs:

```bash
.venv/bin/python -m homog.metrics --config configs/experiments/smoke_cpu.yaml --output-root outputs/generations
```

Reprint the report, or write it as CSV:

```bash
.venv/bin/python scripts/summarize_metrics.py --metrics-dir outputs/generations/metrics/smoke_cpu
```

The strategy thresholds are provisional (D-050). Reproduce their calibration on the hand-written
sets, then build and score the human validation set (two annotators, kappa; Q-013):

```bash
.venv/bin/python scripts/calibrate_strategy_thresholds.py
```

```bash
.venv/bin/python scripts/make_annotation_set.py --config configs/experiments/X.yaml --out-dir annotation/code
```

```bash
.venv/bin/python scripts/score_annotations.py --key annotation/code/key.csv --annotations annotation/code/annotator_1.csv annotation/code/annotator_2.csv
```

List a task's prompts in their fixed order (stable ids), e.g. for a pilot:

```bash
.venv/bin/python -m homog.tasks --task math500 --limit 5
```

## Check the Hub

Verifies every repo and revision in `configs/models.yaml` and `configs/datasets.yaml`, and the
metric models in `configs/metrics.yaml`. It is read-only and downloads no weights; gated repos (Llama 3.1) need an HF token with access.

```bash
.venv/bin/python scripts/verify_hub.py --out-md outputs/hub/verify_hub.md --out-json outputs/hub/verify_hub.json
```
