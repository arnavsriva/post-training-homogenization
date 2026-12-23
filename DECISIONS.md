# DECISIONS.md

Every design decision and trade-off, dated, with the rejected alternative and why. Newest
decisions are appended at the end of their section. "Source: brief" means the decision was
given in the project brief; the rationale written here is the engineering reading of it.

Status tags: **ADOPTED** (in force), **PROPOSED** (needs author sign-off), **OPEN** (undecided).

---

## A. Decisions from the project brief (2026-11-28)

### D-001 Inference-only study. ADOPTED (source: brief)
- Decision: no training; every result comes from sampling public checkpoints.
- Rejected: training our own controlled SFT/DPO/RL ablations.
- Why: 3-week timeline and ~100 Colab CU/month cannot cover 7B training. Public checkpoints of
  real pipelines are also more relevant to the theme track than toy re-trainings.

### D-002 Short paper (4 pages) by default. ADOPTED (source: brief)
- Rejected: long paper (8 pages).
- Why: scope (5 RQs on 2-3 lineages) fits a short paper; the author can switch to long.

### D-003 Primary lineage: Olmo 3 7B Instruct (base -> SFT -> DPO -> RLVR). ADOPTED (source: brief)
- Rejected: Olmo 3 Think as primary; closed-data families (e.g. Qwen) whose intermediate stages
  are not released.
- Why: every stage checkpoint is public, with documented data, plus intermediate RL checkpoints
  for RQ3. Instruct outputs are short enough for `max_model_len` 4096; Think traces are not.

### D-004 Replication lineage: Tulu 3 8B on Llama 3.1 8B. ADOPTED (source: brief)
- Rejected: OLMo 2 lineages; no replication.
- Why: different base family (Llama vs Olmo), similar open-instruct recipe, all stages public.
  Shows the attribution is not an artifact of one base model.

### D-005 RL-Zero control for RQ4. ADOPTED (source: brief)
- Decision: `allenai/Olmo-3-7B-RL-Zero-Code` and `-Math` (RL directly from the Olmo 3 base).
- Rejected: no control; training our own RL-from-base run.
- Why: separates "RL homogenizes" from "RL on top of an already-narrowed SFT+DPO model homogenizes".

### D-006 Olmo 3 Think pipeline is optional. ADOPTED (source: brief)
- Rejected: running Think by default.
- Why: long reasoning traces exceed the 4096-token budget and multiply compute cost.

### D-007 Tasks: HumanEval+, MBPP+, MATH-500, NoveltyBench. ADOPTED (source: brief)
- Rejected: original HumanEval/MBPP tests, GSM8K, ad-hoc creative-writing prompts.
- Why: EvalPlus' extra tests reduce false "correct" labels, which matters for RQ2 (diversity
  *among correct* answers). MATH-500 is the standard answer-checked math set. NoveltyBench was
  built to measure output diversity on open-ended prompts.

### D-008 k = 16 samples per prompt. ADOPTED (source: brief)
- Rejected: k = 10 (NoveltyBench's native protocol); k >= 64 everywhere.
- Why: budget. 16 supports unbiased pass@k for k <= 16 and pairwise diversity on 120 pairs per
  prompt. Risk: see OPEN Q-005 (pass@k crossovers are often reported at larger k).

### D-009 Two decoding configs. ADOPTED (source: brief)
- Decision: `native` = T 1.0, top_p 1.0 (the model's own distribution); `deployed` = T 0.6,
  top_p 0.95 (Ai2's recommended setting).
- Rejected: one setting only.
- Why: native measures what the weights encode; deployed measures what users see. RQ5 sweeps
  beyond these two.
- Verified 2026-11-28: the Olmo-3-7B-Instruct card ("Inference & Recommended Settings") gives
  temperature 0.6, top_p 0.95, max_tokens 32768, and `generation_config.json` of the Olmo 3
  Instruct SFT, DPO and final repos all set T 0.6 / top_p 0.95. The Tulu 3 repos differ, see
  PROPOSED D-025.

### D-010 Compute: Colab Pro, single GPU. ADOPTED (source: brief)
- Decision: L4 24 GB usually, A100 40 GB sometimes, ~100 CU/month; Modal emergency-only.
- Rejected: multi-GPU or paid cloud by default.
- Why: budget.

### D-011 Resumable, idempotent jobs with incremental Drive shards. ADOPTED (source: brief)
- Rejected: monolithic runs that write at the end.
- Why: Colab sessions die without warning; a lost session must cost minutes, not hours.

### D-012 vLLM, bf16, max_model_len 4096, one model at a time, never quantize. ADOPTED (source: brief)
- Rejected: AWQ/GPTQ/bnb quantization to fit larger batches; multiple models per session.
- Why: quantization changes the sampling distribution, the very quantity under study.
- Update 2026-12-01: the truncation reruns of D-045 raise max_model_len above 4096 to fit a
  4096-token budget after the input. That exception needs the author's OK (D-045).
- Update 2026-12-20 (D-070): Think-SFT and the optional Think chain run at max_model_len 5120,
  to fit the author's MATH-500 budget of 4096 new tokens after the input. bf16, no
  quantization, an A100.

### D-013 CPU path with Qwen/Qwen2.5-0.5B-Instruct via a transformers fallback. ADOPTED (source: brief)
- Rejected: developing only on Colab.
- Why: no local GPU; fast local tests catch bugs before they burn CUs.

### D-014 Config-driven experiments, fixed and logged seeds. ADOPTED (source: brief)
- Decision: one YAML per experiment; no hard-coded paths.
- Rejected: CLI flags or constants in code.
- Why: reproducibility and a reviewable record of every run.

### D-015 Generation record schema. ADOPTED (source: brief; two fields added, see note)
- Fields: model_id, revision, lineage, stage, task, prompt_id, sample_idx, decoding config, seed,
  text, token count, entropy summary, timing.
- Added 2026-11-28: `resolved_sha` (the commit a branch name resolved to at run time) and
  `finish_reason` (needed to measure truncation at 4096 tokens, Q-001). Also backend name and
  library versions.

### D-016 Python 3.11, pinned requirements, ruff, pytest, typed small modules. ADOPTED (source: brief)

### D-017 The author commits and pushes; the assistant never runs git commit or git push. ADOPTED (source: brief)

---

## B. Decisions made while setting up the repo (2026-11-28)

### D-018 Pin every stage revision to a commit SHA. ADOPTED
- Decision: `configs/models.yaml` and `configs/datasets.yaml` pin the SHAs that
  `scripts/verify_hub.py` resolved on 2026-11-28 (snapshot in section D).
- Rejected: tracking `main`.
- Why: most Olmo 3 repos received commits on 2026-06-25 ("Update the number of parameters").
  Comparing LFS weight hashes across the commit history showed no weight change since the first
  weight upload (Olmo-3-7B-Instruct: weights last changed in d42dc9de51ee on 2025-11-20; DPO:
  c8c6c3a2e1ea on 2025-11-26; SFT: 894bf551fa26 on 2025-11-17; base: 280b8b16ebb7 on
  2025-10-09). Pinning guards against any future silent weight change.

### D-019 RQ3 checkpoint series is step_050 .. step_400 plus main (= step 450). ADOPTED
- Evidence: `allenai/Olmo-3-7B-Instruct` has branches `step_050` to `step_400` every 50 steps.
  The weights on `main` match none of them (fingerprints in section D); `main`'s weights come
  from commit d42dc9de51ee titled "Upload checkpoint from step 450".
- Decision: treat `main` as step 450, giving 9 RL points (the DPO checkpoint can serve as step 0).
- Caveat: "step 450" rests on a commit title; nothing else on the Hub confirms the step count.
- Rejected: stopping the series at step_400 and plotting `main` separately.

### D-020 NoveltyBench source: `yimingzhang/novelty-bench`. ADOPTED (scoring is OPEN, Q-004)
- Found by Hub search (the brief did not name a repo). Splits: `curated` (100 prompts) and
  `wildchat` (1,000 prompts), fields `id`, `prompt`. Open access, not gated.
- Verified 2026-12-01 (D-040): the dataset card names `data/curated-*.parquet` "100 prompts
  written for the benchmark" (NB-Curated) and `data/wildchat-*.parquet` "1,000 prompts from
  real ChatGPT conversations" (NB-WildChat). At the pinned revision `8d78adfc3896`, both splits
  equal the code repo's `data/curated.jsonl` and `data/wildchat-1k.jsonl` at commit
  `64a23be6b18e` (same ids and prompts, same order). `curated` is the one we use. The repo's
  `curated.jsonl` also has a `category` field (Factual Knowledge 28, Subjective Rankings &
  Opinions 23, Creativity 20, Random Generation & Selection 15, Character & Entity Naming 7,
  Product & Purchase Recommendations 7) that the Hub parquet lacks; not loaded (yet).
- License, verified 2026-12-01: the repository is MIT (`LICENSE`, "Copyright (c) 2025 Yiming
  Zhang"), and it contains `data/curated.jsonl`, so the curated prompts are covered by MIT.
  The Hub card still has no license field.
- License: the dataset card has **no license field**. The code repo
  github.com/novelty-bench/novelty-bench is MIT (GitHub API, 2026-11-28). The `wildchat` prompts
  come from WildChat, which has its own terms. **UNVERIFIED**: those terms; check before
  redistributing any wildchat prompt or generation.
- Official protocol per the card: 10 samples per prompt, max_tokens 2048.

### D-021 MATH-500 identity and license. ADOPTED (resolved 2026-12-01)
- `HuggingFaceH4/MATH-500` has no license field on its card. Its card says it is the 500-problem
  MATH subset OpenAI created for *Let's Verify Step by Step*.
- Verified 2026-12-01: at the pinned revision `6e4ed1a2a79a`, `test.jsonl` equals
  `prm800k/math_splits/test.jsonl` of github.com/openai/prm800k at commit `7ecc794703b2` (the
  Git LFS object, sha256 `35dc41080a36...`): 500 rows, same `unique_id` order, and identical
  `problem`, `answer`, `solution`, `subject` and `level` in every row.
- License: openai/prm800k is MIT and hendrycks/math (the upstream MATH dataset) is MIT (GitHub
  API, 2026-12-01). We still only evaluate on it.

### D-022 Dependency pins follow vLLM's. ADOPTED (numpy pin replaced by D-054, 2026-12-18)
- Decision: `requirements.txt` pins torch 2.14.0 and transformers 5.22.2, the versions
  vllm 0.34.0 requires (`torch==2.14.0`, `transformers>=5.16.1,<5.23.0`, from PyPI metadata).
  `requirements-colab.txt` adds vllm==0.34.0. numpy is 2.4.6 because numpy 2.5.x requires
  Python >= 3.12.
- Rejected: independent local and Colab environments.
- Why: the CPU fallback and the GPU path must use the same tokenizer and model code.
- Verified locally: Python 3.11.15 venv (uv), all core pins install on macOS arm64.
  **UNVERIFIED**: vllm 0.34.0 wheel vs Colab's current CUDA driver and Python version. The
  first Colab smoke run must check this.

### D-023 One model registry. ADOPTED
- Decision: `configs/models.yaml` is the single source of lineages, stages and revisions;
  `verify_hub.py` and (later) all generation jobs read it.
- Rejected: a model list inside the script.
- Why: the config-driven rule; one place to change a revision.

### D-024 verify_hub.py is read-only and privacy-preserving. ADOPTED
- Decision: queries metadata only and downloads no weights; it fetches `tokenizer_config.json`
  only when a repo has no `chat_template.jinja`. It reports whether an HF token is present but
  never the account name. Exit code 1 if a required repo is missing or inaccessible.
- Weight identity is checked by fingerprinting the LFS sha256 of the weight files, not by
  downloading anything.

### D-025 One "deployed" setting for all lineages. ADOPTED (2026-11-28, with D-031)
- Adopted as part of option (a) in D-030, which compares lineages under one protocol.
- Finding: `generation_config.json` of Tulu 3 8B SFT, DPO and final sets T 0.6 / **top_p 0.9**,
  not 0.95.
- Proposal: keep T 0.6 / top_p 0.95 for every lineage so stages and lineages are compared under
  one decoder; report Tulu's shipped 0.9 as a footnote, or run it as a single sensitivity check on
  the Tulu final model if budget allows.
- Rejected alternative: each lineage's own shipped default (confounds lineage with decoder).

### D-026 Extra RL-Zero variants. PROPOSED
- Finding (Hub, 2026-11-28): besides Code and Math, Ai2 released `Olmo-3-7B-RL-Zero-General`,
  `-IF` and `-Mix`, and `Olmo-3.1-7B-RL-Zero-Code` and `-Math`. All declare
  `base_model: allenai/Olmo-3-1025-7B`. The Olmo 3 Math card lists
  `new_version: allenai/Olmo-3.1-7B-RL-Zero-Math`.
- Proposal: keep the brief's Olmo 3 Code/Math as the primary RQ4 control. Add `RL-Zero-Mix`
  (math+code+IF per its card) as an optional, closer match to Instruct's RL mix (math, code, IF,
  general chat per the Instruct card). Add Olmo 3.1 Code/Math as optional checks only.
- Caveat: the Olmo 3.1 cards contain copy-paste errors (the Math card's training description
  says "coding queries", and its 3.1 links point to Olmo 3 repos). Trust repo ids and commits,
  not card prose.

### D-027 Tulu 3's RLVR did not train on code. ADOPTED (as an analysis fact)
- Finding: the `allenai/Llama-3.1-Tulu-3-8B` card's metadata lists one RL dataset,
  `allenai/RLVR-GSM-MATH-IF-Mixed-Constraints`, and the card describes PPO settings for RLVR.
  Olmo 3 Instruct's RL data (per its card) covers math, code, IF and chat.
- Consequence: in Tulu, the DPO -> RLVR code transition is an *off-target* transition. Report it
  as such; it is a natural control for "RLVR homogenizes the domains it rewards".

### D-028 Repo layout. ADOPTED
- `src/homog/{models,generate,tasks,verify,metrics,analysis}`, `configs/`, `scripts/` (thin CLIs),
  `notebooks/` (Colab runners), `tests/` (offline), `paper/`. `outputs/` and `data/` are
  gitignored; shards live on Drive.
- Rejected: flat scripts directory. Why: the CPU and GPU paths must share one tested package.

### D-029 Olmo 3 Instruct-SFT is warm-started from Think-SFT, not from the base. ADOPTED (fact and handling, 2026-11-28, with D-031)
- Evidence: Olmo 3 technical report (arXiv 2512.13961v2, Sec. 5.2.2, "Starting from Olmo 3 Think
  SFT"). The SFT stage of Olmo 3 Instruct is trained starting from the Olmo 3 Think SFT model as a
  "warm-start". Karouzos et al. (2026, Sec. 3.1) state the same. Both were read in the arXiv HTML
  on 2026-11-28.
- Conflict: the Hub card metadata of `allenai/Olmo-3-7B-Instruct-SFT` says
  `base_model: allenai/Olmo-3-1025-7B`, which leaves out the intermediate step.
- Consequence: our "base -> SFT" transition for Olmo Instruct is really base -> Think-SFT ->
  Instruct-SFT, two SFT stages with different data. The brief's lineage (D-003) is incomplete.
- Proposal: add `allenai/Olmo-3-7B-Think-SFT` (already verified, sha 6ff857587e04) as an
  explicit `sft_think_warmstart` stage between base and Instruct-SFT. Report base -> Think-SFT and
  Think-SFT -> Instruct-SFT separately.
- Applied 2026-11-28: `configs/models.yaml` lineage `olmo3_7b_instruct` is now base ->
  `sft_think_warmstart` (Think-SFT @ 6ff857587e04) -> sft -> dpo -> rlvr. Think-SFT is therefore
  a required model. How to sample it within 4096 tokens is Q-008.
- Rejected: keeping the brief's four-stage chain. It would attribute two different SFT stages to
  one transition, and Karouzos et al. already point out the warm start.
- Update 2026-12-20 (D-069): the evidence was re-read, and the source links (sections, PDF pages,
  HTML anchors) are in D-069. Think-SFT now runs in RQ1's main chain, in `main.yaml`.

### D-030 Prior-work check found RQ1 already done on Olmo 3 7B. STOPPED; resolved by D-031
- Finding: Karouzos, Tan & Aletras (2026), "Where does output diversity collapse in
  post-training?", arXiv 2604.16027. It covers stage-wise diversity attribution on 13 Olmo 3 7B
  checkpoints (Think, Instruct, RL-Zero), 15 tasks including code, math and open-ended, K = 16,
  T 0.6 / top_p 0.95. It also decomposes loss among correct outputs on 6 verifiable tasks. Full
  details and the remaining gaps are in `paper/related_work.md`.
- Per the brief ("If someone has already done RQ1 the way we plan, STOP"), no further code was
  written after this was confirmed. `verify_hub.py` and the registry were already written; they
  are needed under any reframing.
- Options for the author:
  - (a) Reframe around the gaps: RQ3 RL dynamics on step checkpoints, RQ5 per-stage decoder
    recovery (which tests Karouzos et al.'s "cannot be addressed at inference time" claim), and
    RQ2 strategy counts linked to a certified pass@k crossover. Present RQ1 as a cross-lineage
    replication (Olmo 3 + Tulu 3, one protocol).
  - (b) Keep RQ1 as the headline but make Tulu 3 and the Think-SFT warm start central.
  - (c) Pick a different question.

### D-031 Reframe around the gaps Karouzos et al. leave open (option a of D-030). ADOPTED (2026-11-28, author)
- Decision (the author chose the recommended option):
  - The contributions are RQ3 (RL dynamics on the `step_` checkpoints), RQ5 (per-stage decoder
    recovery, including min-p, with its quality cost) and RQ2 (whether the loss of distinct
    correct strategies predicts a pass@k crossover against the parent, tested with Yang 2026's
    paired test).
  - RQ1 becomes a cross-lineage replication: Olmo 3 Instruct with the Think-SFT warm start as its
    own stage (D-029), and Tulu 3, both under one protocol (D-025).
  - Karouzos et al. (2026, arXiv 2604.16027) are cited in the introduction as the source of the
    Olmo 3 stage-wise result. Where our tasks overlap with theirs, we compare against their
    numbers.
- Consequences applied now: D-025 and D-029 adopted; `configs/models.yaml`, `CLAUDE.md`,
  `README.md` and `paper/related_work.md` updated.
- Rejected:
  - (b) RQ1 as the headline: one more lineage on top of a published preprint is a weak claim
    for a theme-track paper.
  - (c) A new question: it throws away the verified setup with about five weeks to submission.
- Follow-on proposals (not yet agreed; the author can veto each):
  - **RQ4 becomes a control inside RQ3.** Karouzos et al. already report that RL-Zero keeps 93%
    of base diversity, so a separate RL-Zero result adds little. The RL-Zero repos' own `step_`
    branches allow the same dynamics analysis for RL from base, as a contrast to RL after
    SFT+DPO.
  - **Change the working title.** "Where Does the Diversity Go?" is close to Karouzos et al.'s
    "Where does output diversity collapse in post-training?". Candidates: *"Can Decoding Undo
    Post-Training Homogenization? Stage-wise and RL-step Evidence from Olmo 3 and Tulu 3"*, or
    *"Homogenization During RL: Step-level Dynamics, Decoder Recovery and the pass@k
    Crossover"*.
  - **Run order to fit the budget: Q-009.**

## B2. Decisions made while building the generation pipeline (2026-11-30)

### D-032 Prompt formats live in `configs/prompts.yaml`; code prompts copy EvalPlus. ADOPTED (base-model formats replaced by D-036, 2026-12-01)
- Code (HumanEval+, MBPP+) copies EvalPlus' protocol exactly (github.com/evalplus/evalplus
  @ 26d6d00bb1fd, `evalplus/provider/utility.py` and `vllm.py`, read 2026-11-30):
  - Chat models get the instruction prefix in the user turn and the response prefix plus
    ```` ```python ```` appended after the generation prompt.
  - Base models get the raw task prompt.
  - Stop strings are EvalPlus' own.
  - `tests/test_prompting.py` checks that our builder reproduces EvalPlus' `make_raw_chat_prompt`
    on a ChatML template.
- Data source: the pinned HF mirrors, verified against the EvalPlus release files on
  2026-11-30.
  - HumanEval+ (v0.1.10): all 164 prompts are identical.
  - MBPP+ (v0.2.0): the HF rows hold only the description and test list, so we rebuild EvalPlus'
    prompt as a docstring with the description and first test. 18 HF descriptions keep a
    source URL that the release removes, so we remove URLs. After that, all 378 prompts are
    identical.
- Math and open-ended formats are our own choices:
  - MATH-500 chat: problem + "Please reason step by step, and put your final answer within
    \\boxed{}."
  - MATH-500 plain: "Problem: ... Solution:" with the same instruction, stopping at a new
    "Problem:".
  - NoveltyBench chat: the prompt as is. Whether this matches NoveltyBench's own generation
    script (system prompt or not) is UNVERIFIED.
  - NoveltyBench plain: "User: ... Assistant:", stopping at "\nUser:".
- Templates substitute `{prompt}` verbatim, never with `str.format`, so LaTeX and code braces
  are safe.
- Rejected:
  - Templates in code: this breaks the config-driven rule.
  - The `evalplus` package as a dependency: it pins its own stack, and we only need its prompt
    strings, which are now tested.

### D-033 Every sampling parameter is explicit; the CPU backend has its own sampling loop. ADOPTED
- Finding (transformers 5.22.2 source, `GenerationMixin._prepare_generation_config`): any
  sampling field left unset is filled from the checkpoint's `generation_config.json`. Qwen2.5,
  for example, ships its own repetition penalty and top-k, which would leak in silently.
- Decision:
  - `configs/decoding.yaml` sets temperature, top_p, top_k and min_p for every decoder.
  - The CPU backend does not call `model.generate`. It runs a short sampling loop over
    transformers model forwards, applying temperature, then min_p, then top_k/top_p. That is
    vLLM 0.34's order (`vllm/v1/worker/gpu/sample/sampler.py` @ v0.34.0).
  - vLLM applies a checkpoint's sampling defaults only when no `SamplingParams` are given
    (`LLM.get_default_sampling_params`), and we always pass them.
  - Stop token ids are passed explicitly to both backends: the EOS ids from
    `generation_config.json` plus the tokenizer's EOS.
- Rejected: `model.generate` with a full `GenerationConfig`. It is fragile, because any field a
  future checkpoint sets and we forget would leak in.
- CPU and GPU samples are not bit-identical; the CPU path exists for tests (D-013).

### D-034 vLLM API checked against v0.34.0 source; entropy = top-20 truncated raw entropy. ADOPTED (resolves Q-003; primary entropy statistic replaced by D-038, 2026-12-01)
- Checked in the v0.34.0 tag (`sampling_params.py`, `outputs.py`, `logprobs.py`,
  `config/model.py`, `entrypoints/llm.py`):
  - `LLM(model, revision, tokenizer_revision, dtype, quantization, seed,
    gpu_memory_utilization, enforce_eager, **kwargs)`.
  - `generate(prompts, sampling_params)`, where `sampling_params` may be a per-prompt list.
  - `TokensPrompt` is exported.
  - `SamplingParams` has a per-request `seed` and a `min_p` field.
  - `logprobs_mode` defaults to `raw_logprobs`, i.e. before temperature and top-p. We set it
    explicitly.
  - Each position holds the top-k logprobs (ranks 1..k, `max_logprobs` default 20) plus the
    sampled token.
- Entropy (Q-003 option a):
  - Per generated token we keep the top-20 truncated entropy of the raw (T = 1) distribution,
    and the missing probability mass.
  - Per sample we store the mean, median, p90, max, mean tail mass, and the raw log-likelihood
    of the sampled tokens.
  - The CPU backend also stores the exact entropy. On the Qwen 0.5B smoke run (64 samples) the
    top-20 value averaged 0.51 nats against 0.59 exact, with a mean tail mass of 1.0% (max
    6.5%). That is not negligible. The stored tail mass `m` bounds the exact entropy:
    H_k <= H <= H_k - m log m + m log(V - k).
  - If the 7B runs show a similar gap, add Q-003 option (b): exact entropy by re-scoring a
    subset of samples with transformers.
- Each prompt's token ids come from the HF tokenizer and are passed to vLLM as `TokensPrompt`,
  so both backends see identical inputs. Our ids equal transformers'
  `apply_chat_template(tokenize=True)` for Tulu 3, Olmo 3 Instruct and Qwen2.5 (checked
  2026-11-30).
- UNVERIFIED until the first Colab run: the vLLM 0.34.0 wheel on Colab's CUDA (D-022), and the
  CPU overhead of returning 20 logprobs per token. Set `entropy_topk: 0` to measure that
  overhead.

### D-035 Shard layout, resume rule and seeds. ADOPTED (layout replaced by D-039, 2026-12-01)
- The layout is documented in `src/homog/generate/shards.py`:
  `<root>/<experiment>/<model>@<rev>/<task>-<split>/<decoder>/shard_NNNNN.jsonl.gz`, plus a
  `.done.json` marker per shard, `_unit.json` per unit, and `inputs.jsonl.gz` with the exact
  model inputs.
- A shard is complete when its marker matches the unit fingerprint, the record count and the
  file size.
  - All files are written to a temp name and renamed.
  - The unit fingerprint covers the model SHA, prompt format, prefill, format spec, prompt ids,
    decoder, k, token limits, seed, shard size, entropy k, backend and dtype.
  - A changed setting is refused (`FingerprintMismatchError`) instead of mixing samples.
- Seeds: per prompt, `sha256(base_seed|task|prompt_id|decoder)`, independent of model, batching
  and shard size. A resumed run reproduces an uninterrupted one. This was tested offline, and on
  the CPU a regenerated shard gave identical texts.
- With vLLM, `scripts/generate.py` runs each model in its own subprocess, so the GPU is fully
  freed between models.
- Rejected:
  - A single output file per model: a lost session would cost the whole model.
  - Reading every shard to test completeness: too slow on Drive.

## B3. Decisions made while building the generation engine to the author's spec (2026-12-01)

The author's spec of 2026-12-01 asked for a few-shot base format with a control, renormalized
top-20 entropy with per-token arrays, a manifest-based shard layout with 50 prompts per shard, a
usage log with compute-unit estimates, a `python -m homog.generate` CLI and HF cache cleanup.
Where it differs from D-032 to D-035, the spec wins and the older entries carry a pointer here.

### D-036 Base models get a fixed 3-shot completion format; a control runs chat models in it too. ADOPTED (author spec; NoveltyBench exemplars approved by the author 2026-12-01)
- Why few-shot: base models have no chat template (Q-002). A zero-shot completion prompt leaves
  three things undefined: what an answer looks like, where it ends, and, for math, how the final
  answer is marked. Three exemplars fix all three, so stop strings fire where the answer ends.
- Exact formats (`configs/prompts.yaml`, format `base_fewshot`). The input is
  `exemplar_1 + sep + exemplar_2 + sep + exemplar_3 + sep + template(query)`, where
  `exemplar = template(shot prompt) + response_prefix + shot response` (blank lines at either end
  of the response removed) and `sep` is a blank line (`"\n\n"`) for every task.
  - HumanEval+: template `{prompt}` (EvalPlus' raw prompt), no response prefix. Exemplars:
    HumanEval/0, /1, /2 with their EvalPlus `canonical_solution`. Stop strings: EvalPlus'
    base-model list (`\ndef `, `\nclass `, `\nimport `, `\nfrom `, `\nassert `, `\nif __name__`,
    `\ndef main(`, `\nprint(`, plus three end-of-text markers).
  - MBPP+: template `{prompt}` (EvalPlus' `"""\n<description>\n<first test>\n"""\n`), no
    response prefix. Exemplars: Mbpp/2, /3, /4 with their reference `code`. Stop strings:
    EvalPlus' MBPP list (`\n"""`, `\nassert`, and the shared ones).
  - MATH-500: template `Problem:\n{prompt}\n\nPlease reason step by step, and put your final
    answer within \boxed{}.\n\nSolution:`, response prefix `" "`. Exemplars:
    test/precalculus/807.json, test/intermediate_algebra/1994.json, test/algebra/2584.json with
    their reference solutions, which end in `\boxed{...}`, the format we parse. Stop: `\nProblem:`.
  - NoveltyBench: template `User: {prompt}\nAssistant:`, response prefix `" "`, stop `\nUser:`.
    Exemplars are inline, written by us, because NoveltyBench ships prompts only:
    "What is the chemical symbol for gold?" / "The chemical symbol for gold is Au.";
    "How do I convert a temperature from Celsius to Fahrenheit?" / "Multiply the Celsius
    temperature by 9/5 and then add 32. For example, 20 °C is 20 × 9/5 + 32 = 68 °F.";
    "Write one sentence describing a rainy afternoon." / "Rain tapped steadily against the
    window while the streetlights flickered on early under a gray sky."
- Exemplar choice: for code and math, the first three problems in dataset order (no
  cherry-picking), using the dataset's own reference solutions, so no text of ours enters those
  prompts. They are removed from evaluation for every model and format, so every checkpoint sees
  the same evaluation prompts: HumanEval+ 161, MBPP+ 375, MATH-500 497, NoveltyBench curated 100.
  The seeded prompt subsets are drawn after the removal (no runs existed, so nothing is lost).
- The NoveltyBench exemplars are single-answer requests on topics that do not appear in the
  curated split, so they show the turn format without demonstrating an answer space. They still
  show short answers, which a base model may copy. The author approved them as written on
  2026-12-01, over writing their own.
- The confound: the base -> SFT transition changes the weights *and* the input format, and the
  exemplars themselves may narrow a base model's outputs (anchoring length and style).
  Control: `base_format_control: true` on a chat checkpoint in an experiment runs it in
  `base_fewshot` as well, in `<model>@<rev>~base_fewshot/`, with the same prompts and seeds.
  Then SFT(chat) vs SFT(base_fewshot) sizes the format effect at fixed weights, and
  base vs SFT(base_fewshot) the weight effect at fixed format. `assistant_prefill` (Think-SFT)
  applies to the chat format only.
- Measured input lengths (Olmo 3 and Llama 3.1 tokenizers, 2026-12-01, longest prompt):
  base_fewshot HumanEval+ 824, MBPP+ 395, MATH-500 1,680, NoveltyBench 158 tokens; chat (Olmo 3
  Instruct) 470, 213, 807, 85. All fit in 4096, but see Q-012 for the output budget.
- Rejected:
  - Zero-shot raw prompts for base models (D-032's previous choice). It matches EvalPlus'
    published base-model protocol for code, but leaves math and open-ended answers without a
    defined format or end, and the author asked for few-shot.
  - The Minerva 4-shot MATH prompt: its "Final Answer: The final answer is ..." format differs
    from our `\boxed{}` extraction, and its text would be copied from a third-party repository.
  - Exemplars from another dataset (e.g. MBPP's training split for code): another pinned
    dataset, and HumanEval-style exemplars would have to be rewritten by us.

### D-037 Registry: a stage kind and the publisher's recommended decoding. ADOPTED
- Every stage and checkpoint series has `kind` in base | sft | dpo | rlvr | rlzero (`test` for
  the CPU test model). `stage` stays a unique label, because the Olmo Instruct lineage has two
  SFT stages (Think-SFT warm start and Instruct-SFT). Records carry both (`stage`,
  `stage_kind`).
- `recommended_decoding`, read from each pinned revision's model card and
  `generation_config.json` on 2026-12-01:
  - Olmo 3 Instruct chain (Think-SFT, Instruct-SFT, DPO, final) and the Think chain: the card's
    "Inference & Recommended Settings" gives T 0.6 / top_p 0.95; `generation_config.json`
    agrees.
  - Olmo 3 base: none. The card's quickstart samples with T 1.0 / top_p 0.7 / top_k 0 but does
    not call it a recommendation. Its `generation_config.json` has no sampling fields.
  - RL-Zero (Olmo 3 Code/Math, Olmo 3.1 Code/Math, Mix): none; only a quickstart with
    top_k 50 / top_p 0.95 and no `generation_config.json` sampling fields.
  - Tulu 3 SFT, DPO, final: `generation_config.json` T 0.6 / top_p 0.9. The card gives no
    inference settings; its "Generation Temperature: 1.0" is a PPO training setting.
  - Llama 3.1 8B base: `generation_config.json` T 0.6 / top_p 0.9.
  - Qwen2.5-0.5B-Instruct (test only): T 0.7, top_p 0.8, top_k 20, repetition penalty 1.1.
- Reference only: we sample with the named decoders (D-025 unchanged). Rejected: sampling each
  model with its own recommendation, for the reason given in D-025.

### D-038 Entropy: renormalized top-20 entropy per token, with per-token arrays in a side .npz. ADOPTED (replaces D-034's primary statistic)
- Per generated position, with p_i the model's raw (T = 1) probabilities of its 20 most likely
  tokens, M = sum p_i, and q_i = p_i / M, the primary statistic is H~ = -sum q_i log q_i.
- What it approximates (documented in `src/homog/generate/entropy.py`): the exact entropy
  decomposes as H = h(M) + M H~ + (1 - M) H_tail (h = binary entropy, H_tail = entropy of the
  renormalized tail; tested). So H~ -> H as the tail mass 1 - M -> 0, and H~ <= log 20 =
  2.996 nats however flat the distribution is. H~ is not a bound on H in general. We therefore
  also keep the tail mass per token and the truncated entropy H_k = M (H~ - log M), which is a
  lower bound. The CPU backend also stores the exact H.
- Per sample (in the record): mean, median, p90 and max of H~; the share of tokens with
  H~ > `entropy_threshold` (default 1.0 nats, a round value: the per-token arrays allow any
  threshold later); mean and max tail mass; mean H_k; mean exact H (CPU only); and the raw
  log-likelihood of the sampled tokens.
- Per token: `shard_NNNN.npz` next to each shard holds `entropy` (H~, float16), `tail_mass`
  (float16), `sampled_logprob` (float32), `exact_entropy` (float16, CPU only) and `offsets`.
  Record r's positions are `offsets[r]:offsets[r+1]`, with r = its `token_stats_row`.
  float16 keeps about 3 significant digits (steps of about 0.001 nats near H~ = 1-3).
- Measured on the CPU smoke run (Qwen2.5-0.5B-Instruct, 128 samples of up to 48 tokens,
  2026-12-01; OBSERVATIONS.md): H~ underestimates the exact entropy by 12% in chat format
  (mean 0.494 vs 0.563 nats) and by 20% in base_fewshot format (0.841 vs 1.054). Per token,
  H~ - H was <= 0 at the 95th percentile, with a mean of -0.14 and a 5th percentile of -0.84.
  The gap grows with entropy, so it shrinks differences between flat and peaked models, which
  is exactly the comparison RQ1 and RQ3 make.
- Consequence (PROPOSED): if the 7B runs show a similar gap, add exact entropy for a fixed
  subset of samples by re-scoring them with transformers (Q-003 option b), and report H~ only
  alongside it.
- Rejected:
  - The truncated H_k as the primary statistic (D-034): biased low by construction, most at
    flat positions, i.e. most for base models. The author asked for the renormalized value.
  - Per-token arrays inside the JSON records: k = 16 samples of up to 4,000 tokens each would
    swamp the records.
  - float32 arrays: twice the size, with no analytic gain at this precision.

### D-039 Storage layout v2, usage log, cache hygiene and CLI. ADOPTED (replaces D-035's layout; its seeds and fingerprint guard stay)
- Path: `{output_root}/{run_name}/{model}@{rev}[~format]/{task}/{decoder}/shard_{i:04d}.jsonl`
  plus `.npz`, 50 prompts per shard (`shard_size` default), and one `manifest.json` per unit.
  The manifest holds the unit fingerprint and, per complete shard, its prompt ids, record count,
  file sizes and sha256. JSONL is now uncompressed. `{task}` gets `-{split}` only for a
  non-default split. `inputs.jsonl` per model/format/task keeps the exact inputs.
- Write order per shard: .npz, then .jsonl, then the manifest entry, each to a temp file then
  renamed. A shard is complete only when the manifest lists it with the planned prompt ids and
  the files have the recorded sizes; otherwise it is regenerated and overwritten, so a restart
  never duplicates samples. Temp files left by a killed process are deleted when the unit is
  reopened. Readers (`homog.analysis.run_summary`) read only shards the manifest lists.
- `--limit N` runs the first N prompts per task into the same units. The fingerprint covers the
  full prompt list, and a shard whose planned prompts are a prefix of a recorded shard counts
  as done, so a later full run only adds or redoes the shards that were partial.
- Seeds: per prompt, from (base seed, task, prompt id, decoder name and every decoder
  parameter). Independent of model, format, batching, shard size and `--limit`.
- Usage log: `{output_root}/usage.jsonl` gets one line per `model_load`, per `shard` (tokens/s,
  input and output tokens, wall time) and per `model` (total wall time from planning to the
  end, status, load and generate time, freed cache). Every line carries the GPU name and memory
  (from `nvidia-smi`; torch is not used because initialising CUDA before vLLM would hold GPU
  memory), the rate and `est_units = wall_h x rate`. Rates live in `configs/compute.yaml`:
  L4 1.71/h, A100 40 GB 5.4/h, A100 80 GB 7.5/h (given by the author; not checked against
  Colab's pricing page, UNVERIFIED). An unknown GPU logs `est_units: null`. The total cost is
  the sum over `model` lines; a killed session leaves only its `model_load` and `shard` lines.
  Colab also bills setup and idle time, so the estimate is a lower bound.
- HF cache: after a model's jobs in one invocation finish without error, its cached revision is
  deleted through huggingface_hub's cache API (shared blobs of other cached revisions stay; the
  repo folder goes with its last revision). Not after a failure, since the resume needs the
  weights. `--keep-cache` or `keep_hf_cache: true` (set in `smoke_cpu.yaml`) keeps it. Running
  one model task by task in separate invocations re-downloads it each time; pass `--keep-cache`
  then.
- CLI: `python -m homog.generate --config X.yaml [--model SLUG] [--task T] [--decoding NAME]
  [--limit N] [--keep-cache] [--dry-run]`. The filters are optional and repeatable (default:
  everything in the experiment). `--model` takes `<repo>@<rev>` as `--dry-run` prints it, or
  `lineage/stage` or `lineage/checkpoint`. `scripts/generate.py` is a thin wrapper, and
  `--experiment` is kept as an alias of `--config`. No Colab code is in the package: the output
  root comes from `--output-root`, `$HOMOG_OUTPUT_ROOT` or the YAML, so the same command runs on
  Modal.
- Backend classes are now `VLLMBackend` and `HFBackend` (the config value stays
  `backend: vllm | transformers`).
- Tests: offline, a real subprocess on fake services is SIGKILLed midway, restarted and compared
  with an uninterrupted run (identical records apart from timing fields, identical per-token
  arrays, no duplicate or missing samples, no temp files left). The same test with the real
  Qwen model and `python -m homog.generate` is marked `network`.
- Rejected:
  - Per-shard `.done.json` markers (D-035): one manifest per unit was asked for, and it also
    records which prompts each shard holds, which the `--limit` rule needs.
  - Deleting the whole repo folder from the cache: it would also delete other cached revisions
    of that repo, e.g. a step branch kept with `--keep-cache`.
  - Required `--model/--task/--decoding` flags: the notebook runs whole experiments, and with
    vLLM the CLI already starts one subprocess per model.

## B4. Decisions made while building the task loaders and verifiers (2026-12-01)

The author's spec for this step: common prompt loaders with fixed order, stable ids and
`--limit`; a sandboxed, parallel code verifier against the EvalPlus tests that logs extraction
failures apart from test failures; a math verifier (math-verify or a sympy checker, justified);
unbiased pass@k with bootstrap CIs; verification as its own resumable stage that runs on a Colab
CPU runtime; hand-written correct, incorrect and unparseable tests for each task.

### D-040 One `Prompt(id, task, text, metadata)` type for every task; loaders keep dataset order. ADOPTED
- `homog.tasks.prompts.Prompt` replaces `TaskPrompt` everywhere (generation included): `id`,
  `task`, `text`, `metadata` (strings), and a keyword-only `split`.
- Order is the dataset's row order at the pinned revision; ids are the dataset's own
  (`HumanEval/0`, `Mbpp/2`, MATH `unique_id`, `curated-0`). Nothing is sorted or renumbered, so
  an id always names the same problem and the generation engine's subsets and shards are
  unchanged.
- Metadata now carries what verification needs:
  - code: `entry_point`, `test` (the EvalPlus harness), `reference` (a complete reference
    program), and `solution` (the few-shot exemplar, as before). MBPP+ rows have no entry-point
    field, so it is read from the harness's last line (`assertion(<name>(*inp), ...)`, present
    in all 378 tasks). MBPP+ `test_imports` (10 tasks: `import math`) are kept.
  - math: `answer`, `subject`, `level`, `solution`.
- `--limit`: `load_task_prompts(..., limit=N)` returns the first N prompts in dataset order,
  and `python -m homog.tasks --task T [--split S] [--limit N] [--jsonl]` lists them.
  `python -m homog.generate --limit N` and `python -m homog.verify --limit N` do the same for
  pilots.
- Datasets re-verified for this step: MATH-500 (D-021) and NoveltyBench (D-020).
- Rejected: one type per task, which would push task branches into every stage. Also rejected:
  storing tests outside the prompt, which would mean a second loader for the same rows.

### D-041 Code verification: EvalPlus' published harnesses, run in a sandboxed subprocess per program. ADOPTED
- **Tests.** The `test` field of the pinned `evalplus/humanevalplus` and `evalplus/mbppplus` Hub
  datasets is EvalPlus' executable harness: base plus extra inputs, expected outputs, and
  EvalPlus' `assertion` helper (exact match, or a float tolerance). HumanEval+ defines
  `check(candidate)` and we append `check(<entry_point>)`; MBPP+ calls the entry point itself.
  Nine tasks compute expected values at test time with a `ref_func` (HumanEval/14, 15, 83,
  100, 130, 139; MBPP 88, 255, 630).
- **One patch.** The published HumanEval/32 (`find_zero`) check line is
  `assert _poly(*candidate(*inp), inp) <= 0.0001`. It unpacks the returned float and swaps the
  arguments, so even the reference solution fails. It is replaced with
  `assert abs(_poly(*inp, candidate(*inp))) <= 0.0001`, EvalPlus' own `find_zero` rule. A
  patch that no longer matches raises, so a dataset revision change cannot pass silently.
- **Reference check per machine.** Before a task's samples are judged, its reference solution
  runs through the same sandbox. Every verdict records `reference_ok`, and pass@k leaves out
  prompts whose reference fails on the verifying machine. Locally (macOS arm64), 541 of 542
  references pass with the patch. The exception is Mbpp/590 (`polar_rect`): its expected
  nested floats differ from macOS's libm in the last digit, and exact comparison fails
  (OBSERVATIONS 2026-12-01). On Linux, the network test requires all 542 to pass; that test
  has not run on Linux yet.
- **Timeouts.** One wall-clock limit per program: clamp(4 x the reference's wall time on the
  same machine, 4 s, 60 s) (`configs/verify.yaml`). This is in the spirit of EvalPlus'
  ground-truth time limits, but for the whole suite rather than per input. Reference wall
  times locally: median 0.08 s, p95 0.14 s, max 7.4 to 7.6 s (Mbpp/599).
- **Sandbox** (`homog.verify.sandbox`, `_sandbox_child.py`). Code never runs in the main
  process. Each program gets:
  - a fresh `python -s -P` in a fresh temp directory, in its own session, killed as a group
    at the timeout;
  - RLIMIT_CPU and a watchdog thread, so an orphan also stops;
  - RLIMIT_AS of 4 GB, on Linux only (macOS does not enforce it; every verdict records
    `memory_limit_enforced`);
  - RLIMIT_FSIZE 16 MB, no core dumps;
  - a scrubbed environment: PYTHONHASHSEED=0 (set iteration order, and so verdicts,
    reproducible), single-threaded BLAS, HOME/TMPDIR inside the temp dir;
  - stdout discarded;
  - HumanEval's reliability guard (os.kill, os.system, shutil.rmtree, subprocess.Popen, ...
    set to None).

  The solution and the harness run in separate namespaces: the harness sees the solution's
  names, but its `assertion`, `inputs` and `ref_func` never replace the solution's globals. A
  result file carries a per-run nonce, so a program that exits early cannot pass. This guards
  against accidents, not an adversary (no network or filesystem isolation).
- **Parallelism.** A thread pool of `--workers` (default: CPU count) waiting on subprocesses.
  Identical programs for the same problem run once per process and are reused (`cache_hit`).
- **Extraction** (`homog.verify.code_extract`, pure):
  - Chat: the response is the assistant prefill plus the text. Its Python fenced blocks are
    read, an unclosed last one included; with no fence, the response is read as bare code.
  - Base few-shot: the prompt text plus the completion, as EvalPlus runs base models.
  - Each candidate is cut to its longest parseable span of whole top-level statements, so a
    truncated function is dropped rather than cut inside its body.
  - The program is the entry point's definition from the last block that defines it, plus
    everything it reaches by name: helpers, classes, constants, imports, from any block or from
    the task prompt (lowest priority). This gives `from typing import List`, and helpers like
    `poly`, when a response uses them without repeating them.
  - Example calls, prints, asserts and `__main__` blocks are dropped. A function's local
    variable does not pull in a same-named top-level statement.
- **Failure taxonomy.** These are recorded separately, because the paper needs the distinction:
  - Extraction failures (`status: extraction_failed`):
    - `no_code`: no function definition at all;
    - `syntax_error`: definitions that do not parse;
    - `missing_entry_point`: parseable code under another name.
  - Test failures (`status: fail`): `wrong_answer` (a harness assertion), `runtime_error`
    (any other exception, including an assert inside the solution or SystemExit), `timeout`,
    `memory`, `crashed` (died without a result).
  - A truncated program that still parses is run, and its verdict carries `truncated`
    (Q-001). Since D-045, a truncated sample whose program cannot be extracted is
    `truncated_no_answer` (status `fail`), not an extraction failure.
- **Deviations from EvalPlus**, all small:
  - one timeout per program, not per input;
  - names from the task prompt are available to the solution;
  - separate harness namespace;
  - inputs are not deep-copied between candidate and `ref_func` calls (the published
    harnesses do not do it either).
- **Rejected:**
  - The `evalplus` package (0.3.1). Its core requirements include the openai, anthropic and
    google-generativeai SDKs, `transformers` and `datasets` (PyPI, 2026-12-01). It also
    downloads its own data release instead of using our pinned revisions, and its checker runs
    candidates in `multiprocessing` children of the evaluating process.
  - Recomputing expected outputs locally from the canonical solutions, which is EvalPlus' own
    way and avoids the Mbpp/590 platform issue. It needs the harness rewritten into inputs and
    outputs; the per-machine reference check catches the same problem more simply.
  - Counting truncated programs as extraction failures: it would hide a model that finishes
    its function and then rambles past the budget.

### D-042 Math verification: our answer extraction, then math-verify for equivalence. ADOPTED
- **Extraction** (`homog.verify.math_answer`, pure):
  1. The content of the last `\boxed{}` (also `\fbox{}` and `\boxed 5`), with balanced braces.
     If the last box is unterminated (truncation), it gives no answer, rather than falling back
     to an earlier, intermediate box.
  2. Otherwise, the text after the last "the answer is", "final answer is" or "final answer:",
     up to the end of its math span or sentence.
  3. Nothing found is `no_answer`, an extraction failure.
  4. Since D-045, a truncated sample needs a complete answer, and without one it is
     `truncated_no_answer`, not `no_answer`.
- **Equivalence** (`homog.verify.math_check`):
  - First, an exact match after aggressive string normalization (`$`, `\left`/`\right`, spacing
    commands, `\dfrac`, degrees, `%`, `\text{}`, whitespace). This path can only say "equal".
  - Otherwise, math-verify 0.9.0 parses both answers wrapped in `\boxed{}`, with its LaTeX
    extraction only, and compares them: symbolic and numeric equality (6-digit rounding),
    sets, intervals, equations such as `x = 5` vs `5`, and matrices.
- **Why math-verify over a sympy-based checker** (for example the PRM800K `grader.py`):
  - It parses LaTeX with an ANTLR grammar (latex2sympy2_extended) and normalizes units,
    percentages, `\text`, malformed operators and boxed answers, which we would otherwise
    have to write and test ourselves.
  - Its README reports the highest accuracy on MATH among the evaluators it compares (the
    claim was not re-checked here).
  - It is maintained (huggingface/Math-Verify, Apache-2.0).
  - The PRM800K grader parses with `sympy.parsing.sympy_parser.parse_expr` (checked in its
    source), which evaluates Python and is unsafe on model output. For the same reason we do
    not use math-verify's plain-expression extraction, which also goes through `parse_expr`.
- **Timeouts.** math-verify's own limits (5 s per parse and per comparison) use
  `signal.alarm`, so checks run in the main thread of worker processes. `homog.verify.pool`
  keeps persistent spawned workers and kills and replaces one whose check runs past 30 s. A
  sympy computation stuck in C ignores the alarm. Such a check is `checker_error` (status
  `fail`, counted separately). Identical (gold, answer) pairs are checked once per process.
- **Validation.**
  - All 500 MATH-500 reference solutions extract and verify (by the string path, since the
    gold answers are copied from those solutions).
  - The same answers with "+1" appended all fail.
  - Hand-written equivalences pass: `\frac12` vs 0.5, `6 - 5i` vs `-5i+6`,
    `x^2+7x+10` vs `(x+2)(x+5)`, `\text{(C)}` vs C.
  - Non-equivalences fail: `[-2,7]` vs `(-2,7)`, `\pi` vs 3.14159.
- **Pins:** math-verify 0.9.0, latex2sympy2_extended 1.11.0 (math-verify's exact
  requirement), antlr4-python3-runtime 4.13.2, sympy 1.14.0 (torch's version). They are in
  `requirements-verify.txt`.

### D-043 Verification is its own resumable stage, CPU only, beside the generation tree. ADOPTED
- **Command:** `python -m homog.verify --config X.yaml [--model] [--task] [--decoding]
  [--limit N] [--workers N] [--recompute] [--dry-run]`. `scripts/verify.py` is a thin wrapper,
  and `notebooks/colab_verify.ipynb` runs it on a CPU runtime. It imports neither torch nor
  vLLM, and `requirements-verify.txt` installs only the CPU stack. `requirements.txt` now
  includes that file, so each pin is written once.
- **Layout:** each generation unit `<root>/<run>/<model>/<task>/<decoder>/` gets a verdict unit
  at the same path under `<root>/verdicts/`. Verdict shard i holds one record per sample of
  generation shard i, in order, with `generation_row`. `verdicts` is now a reserved experiment
  name.
- **Resume:** the same manifest code as generation (D-039): atomic writes, a shard is done only
  if listed with its prompt ids and file sizes, and stale temp files are removed.
  - Each verdict shard's manifest entry records the sha256 of the generation shard it judged.
    A rewritten generation shard (a `--limit` shard later completed) is therefore judged
    again.
  - The unit fingerprint holds the verifier name, version and settings, the dataset revision
    and split, and the generation fingerprint. A different fingerprint is refused;
    `--recompute` deletes that unit's verdicts and redoes them (verdicts are cheap).
  - Only generation shards the generation manifest lists as complete are read, one at a time,
    so verification can follow a generation run that is still writing.
  - A killed verification resumes to the same verdicts as an uninterrupted one (test).
- **Verdict record** (`homog.verify.records.VerdictRecord`):
  - the sample's identity (model, revision and SHA, lineage, stage and kind, task, split,
    prompt id, format, decoder, sample index, seed);
  - `finish_reason` and `truncated`; since D-045 (schema 2) `truncated` follows the grading
    rule, and `stop_cut`, `n_tokens` and `max_tokens` are added;
  - `status` (pass | fail | extraction_failed) and `outcome` (D-041, D-042, D-045);
  - `extraction_method`, `extracted` (the program run, or the final answer: kept for RQ2's
    strategy analysis), `expected`, `match`, `error`, `failed_test_index`, `reference_ok`,
    `timeout_s`, `memory_limit_enforced`, `cache_hit`, `exec_wall_s`, platform and time.
- **Scope:** NoveltyBench units are skipped (open-ended; scoring is Q-004).
- **Usage log:** `<root>/usage.jsonl` gets one `verify` line per invocation (wall time, units,
  verdicts, outcome counts, workers). There is no CPU rate in `compute.yaml`, so `est_units` is
  null.
- **Smoke run:** `smoke_cpu.yaml` `max_new_tokens` goes from 48 to 384. At 48 tokens every MATH
  sample and 31 of 32 chat code samples were truncated, so verification could only show
  extraction failures.
- **Rejected:**
  - Verdict files inside the generation unit directories: generation deletes stale temp files
    in its units, and a verifier on another runtime could lose a file in flight.
  - Verifying inside the generation job: that would spend GPU time on CPU work.

### D-044 pass@k: the unbiased estimator per prompt, a percentile bootstrap over prompts. ADOPTED
- **Estimator.** Per prompt with n samples and c passes, pass@k = 1 - C(n-c, k)/C(n, k), in
  Chen et al.'s (2021) stable product form, for k = 1..16 (up to the smallest n).
- **Aggregation.** A model's pass@k is the mean over prompts.
- **CI.** The 95% percentile bootstrap over prompts: 10,000 resamples, a fixed seed, values in
  `configs/verify.yaml`. Prompts are resampled and samples are not, since the estimator already
  averages over them.
- **What counts as a pass.** Only `status == pass`; extraction failures count as failures.
  Prompts whose reference solution fails on the verifying machine are left out.
- **Truncation:** every sample counts, truncated ones included, and each prompt of a cell
  must have the same n (D-045, the author's Q-001 decision).
- `scripts/summarize_verdicts.py` prints the count table and pass@k with CIs.
- Yang 2026's paired test for the RQ2 crossover is not part of this step.
- **Rejected:** a normal-approximation CI. Pass@k is bounded and skewed near 0 and 1, which
  is where small subsets and large k put it.

## B5. The author's truncation decision (2026-12-01)

### D-045 Truncated samples stay in pass@k, graded as they are; cells above 5% get a rerun. ADOPTED (author, 2026-12-01; resolves Q-001)
- **The decision** (the author's words, condensed):
  - Truncated samples (`finish_reason == "length"`) stay in the pass@k denominator and are
    never dropped: n = 16 per prompt.
  - They are graded as they are. They pass only if a complete gradable answer exists before
    the cutoff (math: a `\boxed{}` or "answer is"; code: the extracted code passes the
    tests). Otherwise they fail.
  - A `truncation_rate` column per checkpoint x task x decoding, kept apart from extraction
    failures and test failures.
  - A cell above 5% truncation is flagged in `status.py`. A rerun of only its truncated
    prompts at a larger max_tokens (math 4096) is queued. If conclusions differ, both results
    are reported.
  - Base few-shot outputs are cut at the first stop sequence before grading. A base model that
    continues into the next example has a stop-sequence problem, not a truncation.
  - **Why:** dropping truncated samples would inflate pass@k for verbose checkpoints (likely
    RLVR) and bias the stage comparison.
- **Grading** (`homog.verify.truncation`; the stage applies it before and after each
  verifier):
  - **Stop cut.** Base few-shot text is cut at its first stop string. The strings are the
    record's own (what generation used) plus `grading.base_fewshot_extra_stops` from
    `configs/verify.yaml`, which is empty for now.
    - Both backends already stop at the record's strings, so today the cut matters only for a
      stop string added after generation. Adding one fixes a run-on without regenerating.
    - The string cut at is stored as `stop_cut`.
  - **Truncated** means `finish_reason == "length"` and no grading cut.
  - **Math.** A truncated sample counts only a complete answer:
    - A closed box. `\boxed 5` needs something after it.
    - Or a stated answer ended by a closing math delimiter, a sentence end with more text
      after it, or a line break. "the answer is 12" at the very end may be "125" cut off.
    - As before (D-042), an unterminated last box gives no boxed answer, rather than an earlier
      box the model had moved past. An earlier complete "the answer is" can still be taken.
  - **Code** is unchanged: the extracted program is run, so a truncated program passes only if
    it passes the tests.
  - **Nothing gradable.** A truncated sample with nothing gradable gets outcome
    `truncated_no_answer`, with status `fail`. The extraction failure it would otherwise have
    been is kept in `error`.
    - `extraction_failed` therefore counts finished outputs only.
    - `truncated_no_answer` gets its own column.
  - **Versions.**
    - The policy version (`truncation-1`) and the extra stops are part of each verdict unit's
      fingerprint.
    - The math verifier is now `math-2`. Verdict schema 2 adds `stop_cut`, `n_tokens` and
      `max_tokens`.
    - Verdicts made before this are refused until `--recompute`.
- **Counts.**
  - `verdict_counts` has `truncation_rate`, the `truncated` count and `stop_cut` per model x
    format x task x decoder, before the status columns.
  - A truncated sample is counted as a pass, a test failure or `truncated_no_answer`, never as
    an extraction failure.
  - `scripts/summarize_run.py` uses the same truncation rule.
- **pass@k:** every sample counts. `passk_table` now refuses a cell whose prompts have
  different n.
- **Status and reruns** (`scripts/status.py`, `homog.analysis.truncation`):
  - It reads the generation shards, so verification is not needed and NoveltyBench is
    included.
  - It prints each cell's truncation rate and flags cells strictly above
    `truncation.flag_rate` (0.05).
  - For flagged cells it writes one experiment config per model and budget to
    `<output_root>/reruns/<run>/`, under the run name `<run>_rerun`:
    - only prompts with at least one truncated sample, with all k samples of each;
    - the original's seeds, decoders and settings;
    - `max_new_tokens` from `truncation.rerun_max_new_tokens`.
  - Rewriting an unchanged config is a no-op. The table shows each flagged cell's rerun as
    to queue, queued, generated or verified.
  - **Prompt selection.** An experiment's task entry takes a new `prompt_ids` field, which
    selects exact prompts in dataset order. Unknown ids and few-shot exemplars are errors.
    `reruns` is now a reserved run name.
  - **Overlap.** One config per model can cover several cells, so it runs the union of their
    truncated prompts in every flagged format x task x decoder of that model. A few prompts are
    rerun in cells where they were not truncated, and those samples are not used.
  - **Same seeds.** A deterministic backend continues each original sample past the old
    cutoff, so the comparison isolates the budget. This holds for the CPU backend. For vLLM
    it holds only up to batch-dependent numerics (UNVERIFIED for our runs).
  - Prompts whose original budget was already at or above the rerun budget are not queued. A
    note says so.
- **Both results.** `scripts/summarize_verdicts.py --rerun-dir` swaps in the rerun.
  - In flagged cells only, each truncated prompt's samples are replaced by its rerun samples,
    when the rerun has all n of them.
  - It prints pass@k both ways. `differs` marks rows where the rerun estimate lies outside the
    original's 95% CI. The original is the primary result. A two-sided check was rejected: on
    the 2-prompt smoke run the rerun's bootstrap CI collapsed to a point and flagged a
    borderline row.
  - Whether the paper's conclusions differ is the author's call; the flag only shows where to
    look.
- **Choices made here** (the author may change them):
  - **Code and NoveltyBench** also get a 4096 rerun budget, since the decision named math only.
    One number keeps one config per model.
  - **max_model_len for reruns. Needs the author's OK.** 4096 new tokens do not fit in D-012's
    4096-token context alongside any prompt. A rerun's max_model_len is therefore the longest
    input of its units plus the budget. With Q-012's measured longest MATH-500 inputs (1,681
    tokens in base few-shot, 807 for Olmo 3 Instruct in chat), that is up to about 5,800 and
    4,900.
    - This is the only place the pipeline exceeds D-012's 4096. `status.py` prints a warning.
    - The alternative is to cap it at 4096. A rerun then gains only if the main runs use a
      smaller `max_new_tokens` (Q-012 option a).
    - Memory: Olmo 3 7B needs 512 KiB of KV cache per token (Q-007), so a 5,800-token sequence
      takes about 2.8 GiB. An L4 (about 11k cached tokens) then holds one or two such sequences
      at once; prefer an A100.
  - **"Exceeds 5%"** is read as strictly above 0.05.
- **Not covered by the decision:** whether truncated samples enter RQ2's strategy clustering
  (Q-001's proposal excluded them). To be decided when that analysis is built.
- **PROPOSED, needs the author: end base few-shot MATH-500 solutions at their first box.** On
  the smoke run, 6 of 8 truncated base few-shot MATH-500 samples closed their `\\boxed{}`
  answer and then ran on into another problem without the `Problem:` header the stop string
  catches (OBSERVATIONS 2026-12-01).
  - All three exemplar solutions end with their box: the box is followed at most by `.`, `$`
    or `\end{align*}` (checked 2026-12-01). The format's own pattern therefore ends a solution
    there.
  - Proposal: for base few-shot MATH-500 only, grading cuts after the sentence holding the
    first closed box (`stop_cut: "first_box"`). Such a sample is then not truncated, and it
    is graded on that box.
  - Rejected for now: a longer list of stop strings, since run-ons start with arbitrary
    solution text.
  - Not built yet. Check how often Olmo/Llama base models do this in the throughput run
    first.
- **Rejected:**
  - Dropping truncated samples: the author's reason above.
  - Counting truncated samples without an answer as extraction failures: that mixes length with
    format, so RLVR's verbosity would look like a formatting problem.
  - A fourth status `truncated`: the decision says such samples fail, and the outcome already
    keeps them apart.
  - Taking an earlier complete box when the last one is cut off: that grades an answer the
    model had moved past.
  - Rerunning whole cells: the decision says only the truncated prompts, and whole cells would
    cost k samples for every prompt.
  - Keeping rerun configs in the repo's `configs/experiments/`: on Colab the repo is a fresh
    clone, so they would be lost, while Drive (the output root) keeps them.

---

## B6. Decisions made while building the diversity metrics (2026-12-18)

The author's spec for this step: each metric a pure function over one prompt's k samples
returning a scalar, aggregated over prompts with bootstrap CIs, each docstring citing its
source. The metrics are semantic (embedding Vendi and mean pairwise cosine distance),
lexical/template (distinct-1/2/3, Self-BLEU, gzip compression ratio, POS n-gram diversity with
spaCy), NoveltyBench-style distinct classes, and strategy diversity among correct code and
math solutions. Every metric is reported raw and length-controlled. The step also includes a
150-pair annotation kit with kappa scoring, and the tests listed in the spec.

### D-046 Per-prompt metric records; aggregation is a paired percentile bootstrap over prompts. ADOPTED
- **Unit.** `homog.metrics.prompt_metrics.prompt_metrics` computes every metric of one prompt's
  samples. Each metric is a pure function in `homog.metrics.diversity` (or `code_strategy`,
  `math_strategy`), with its source cited in the docstring. A metric that is undefined for a
  prompt is None (fewer than 2 usable samples, or no text). It is never 0.
- **Which metrics each task gets** (`configs/metrics.yaml`):
  - every task: Vendi and mean cosine distance;
  - NoveltyBench: the lexical and template metrics and distinct classes;
  - code and math: the strategy metrics.
- **What text each metric sees.** Responses are taken as graded (D-045: cut at the first stop
  for base few-shot); truncated samples are kept.
  - Code: the semantic view is the verifier's extracted program, normalized as in D-050.
    Samples without a program are left out; the record keeps the indices it used.
  - Math and NoveltyBench: the graded response.
- **Aggregation** (`homog.analysis.diversity_summary`).
  - Cells (checkpoint x format) are compared within a group of the same task and decoder.
  - For each metric, a group uses the prompts on which it is defined in every cell. This
    paired set keeps cells comparable when, say, one checkpoint solves fewer problems.
  - The report gives the paired count and each cell's own defined count.
  - CI: 95% percentile bootstrap with 10,000 resamples. The same resampled prompts are used
    for every cell of a group, so differences between cells keep their pairing.
  - A metric a task computes but that is never defined in every cell is printed as n/a, not
    dropped.
- **Rejected.**
  - Averaging each cell over its own defined prompts: cells would then be compared on
    different problems.
  - Pooling all samples of a cell before computing a metric: that mixes between-prompt
    variety into within-prompt diversity, which is what we measure.

### D-047 Embedders: GTE-ModernBERT for text, UniXcoder for code; float32; cached per shard. ADOPTED
- **Text:** `Alibaba-NLP/gte-modernbert-base` at `e7f32e3c00f91d699e8c43b53106206bcc72bb22`.
  - Apache-2.0, 149M parameters, ModernBERT (Warner et al., arXiv 2412.13663), mGTE training
    (Zhang et al., EMNLP 2024 Industry, arXiv 2407.19669).
  - CLS pooling, as its `1_Pooling` config and card say. No remote code.
  - Its 8,192-token window holds a whole 4,096-token response, so nothing is cut.
  - The card's example scores were reproduced on CPU before adopting it.
- **Code:** `microsoft/unixcoder-base` at `5604afdc964f6c53782a6813140ade5216b99006`.
  - Apache-2.0, RoBERTa architecture (Guo et al., ACL 2022, arXiv 2203.03850).
  - Uses the reference encoder-only recipe from microsoft/CodeBERT `UniXcoder/unixcoder.py`:
    input `<s> <encoder-only> </s> code </s>` at most 1,023 tokens, then the mean of the last
    hidden states, L2-normalized.
  - It was trained for code-to-code similarity, and its 1,024 positions hold any correct
    program we see.
- **Precision and device.** Models load in float32 on any device. Half precision would move
  distances near the clustering thresholds, the same reason we never quantize. Device is
  `--device auto|cpu|cuda`. It is provenance, not part of the fingerprint, on the expectation
  that CPU and GPU agree to float rounding. This is not yet checked on a GPU: compare a shard's
  vectors on the first Colab run.
- **Cache.** `<output_root>/embeddings/<repo>@<rev12>~<pooling>-<max_len>/<unit>/shard_NNNN.<view>.npz`
  stores the sha256 of each text and its float32 vector. Only texts not yet stored are
  embedded, and each write is atomic.
  - On Colab the cache lives on Drive. A killed session loses at most one shard's batch.
  - Re-running with a new clustering threshold re-clusters cached vectors without
    re-embedding.
  - Code's semantic and strategy views are the same normalized programs, so they share one
    file.
- **Hub check.** All four metric repos pass `scripts/verify_hub.py`, which now reads
  `configs/metrics.yaml` (2026-12-18, outputs/hub/verify_hub.md).
- **Rejected.**
  - `nomic-ai/modernbert-embed-base`: needs task prefixes, so one more convention to get
    right.
  - `sentence-transformers/all-mpnet-base-v2`: 514 positions, which would cut long math
    responses.
  - `BAAI/bge-m3`: 568M parameters, slow on the CPU fallback.
  - `nomic-ai/CodeRankEmbed` and `Salesforce/codet5p-110m-embedding`: both need
    `trust_remote_code`.
  - One embedder for both text and code: a text model does not see program structure, and
    UniXcoder is not trained on prose.

### D-048 Distinct outputs: NoveltyBench's released v1.0 partition (DeBERTa classifier), reproduced exactly. ADOPTED
- **Source.** NoveltyBench (Zhang et al. 2025) released its partitioning in
  github.com/novelty-bench/novelty-bench `src/partition.py` (MIT, commit 64a23be6b18e). We use
  the classifier path:
  - classifier `yimingzhang/deberta-v3-large-generation-similarity` at `4e11444c12ad…`;
  - tokenizer of `microsoft/deberta-v3-large` at `64a8c8eab3e3…`;
  - input `[CLS] a[:128] [SEP] b[:128] [SEP]`, with token types 0 through the first [SEP];
  - score = softmax[1]; equivalent if the strings are identical or the score exceeds 0.102;
  - a response joins the first class whose head (first member) it matches.
- **Checked.**
  - The tokenizer's ids equal raw sentencepiece's on prose, unicode, emoji and code. The
    transformers 5.22 warning about an "incorrect regex pattern" does not apply to DeBERTa-v3.
  - Our padded batches match their one-pair-at-a-time scores to 1e-7 (`tests/test_metrics_network.py`).
- **Licence.** The classifier repo declares no license: UNVERIFIED. The repository code is
  MIT. We only run inference.
- **Rejected.**
  - NoveltyBench v1.1, now their default. It partitions with paid API judges, its numbers are
    not comparable with v1.0 (their README), and it would send model outputs to an external
    service.
  - Embedding-threshold clustering: the spec allows it only if no released method exists.
- **Known weakness** (their README: classifier ARI 0.29-0.80, against 0.90-0.97 for the
  judges; OBSERVATIONS 2026-12-18). The window is 128 tokens per side, and short texts can
  land near the threshold. So distinct classes is reported beside the embedding metrics,
  never alone.

### D-049 Lexical and template metrics follow their reference implementations. ADOPTED
- **Tokens.** Regex `\w+|[^\w\s]`, case kept. The same tokens are used for every lexical
  metric, and n-grams never cross sample boundaries.
- **distinct-n** (Li et al., NAACL 2016, arXiv 1510.03055): distinct n-grams divided by the
  total number of tokens across the k samples. That is the paper's definition (Table 2
  caption); the more common "divided by total n-grams" (Tevet & Berant 2021) is rejected so
  that the cited definition is the one computed.
- **Self-BLEU** (Zhu et al., Texygen, SIGIR 2018, arXiv 1802.01886): each sample's BLEU-4
  (NLTK `sentence_bleu`, uniform weights, smoothing method1) against the other k-1 samples as
  references, averaged. Texygen's code defaults to 3-grams; we use 4, the BLEU default, and
  set it in config.
- **Compression ratio** (Shaib et al. 2024a, arXiv 2403.00553, eq. 4): the size of the
  samples joined by spaces, divided by the size of their gzip (level 9, no timestamp). Their
  package gzips twice; we do not, a deviation noted in the docstring.
- **POS templates** (Shaib et al. 2024a; Shaib, Elazar, Li & Wallace, EMNLP 2024,
  arXiv 2407.00211). Penn Treebank tags come from spaCy `en_core_web_sm` 3.8.0, with only
  tok2vec and tagger, all tokens kept, as in their package. Two metrics:
  - the POS compression ratio;
  - POS distinct-6: distinct tag 6-grams divided by tags, at n = 6 as in Shaib et al. 2024b.
    Their count of corpus-level repeated templates is a corpus statistic, not a per-prompt
    one, so we do not use it.
- **Pins.** nltk 3.10.4, spacy 3.8.21, and the model wheel by URL with its sha256 in
  requirements.txt.

### D-050 Strategy diversity counts only correct solutions; normalized ASTs and clusters for code, clusters of answer-stripped reasoning for math. ADOPTED (thresholds PROVISIONAL until D-053's annotation)
- **Correct** means verdict status `pass`. Prompts whose reference fails on the verifying
  machine are left out, as in pass@k.
  - Truncated passing samples are included (`strategy.include_truncated: true`). Under D-045
    a passing truncated sample holds a complete answer. **The author decided this on
    2026-12-18** ("keep them in"), closing Q-001.
  - Rejected: excluding them, Q-001's original proposal. It would make c, and so which
    prompts reach c >= 2, depend on the token budget rather than on the model's solutions.
    The switch stays in config for a sensitivity check only.
- **Code, structural:** `homog.metrics.code_strategy`, normalizer `ast-2`. Following Type-2
  clone detection (Roy, Cordy & Koschke 2009; Baxter et al., ICSM 1998), it:
  - parses the extracted program;
  - drops docstrings, bare constants, imports and type annotations;
  - renames bound identifiers to `v0, v1, …` in order of first appearance (attributes,
    keywords and unbound names such as builtins are kept);
  - replaces literals with one per type (`True`, `False`, `None` kept);
  - hashes `ast.dump`.
  The count is distinct hashes.
- **Code, embedding:** UniXcoder on the normalized source, average-linkage agglomerative
  clustering on cosine distance at 0.08.
- **Math:** GTE on the reasoning with `\boxed{}` and the final-answer sentence removed
  (`strip-answer-1`), average linkage at 0.16. All correct answers to a problem agree, so the
  answer would only pull samples together.
- **Reported per prompt** for c correct solutions:
  - `distinct`: the count;
  - `distinct_ratio`: distinct / c, as the spec asks;
  - `pair_diff`: the share of correct pairs in different groups, which is unbiased
    Gini-Simpson. Unlike the ratio, it is comparable across different c.
- **0 or 1 correct.** With c = 0 there is nothing to count. With c = 1 the count is trivially
  1, which would make a checkpoint that rarely solves a problem look diverse (ratio 1). Both
  get None, are left out of the aggregates, and keep their c, so coverage is visible.
- **Calibration** (`scripts/calibrate_strategy_thresholds.py` on the hand-written sets in
  `homog.metrics.calibration`):
  - Code, 86 pairs from 4 problems, 14 same-strategy:
    - the AST hash merges 4/14 same pairs and keeps 72/72 different pairs apart, so it is
      precise and strict;
    - raw-source embeddings carry no strategy signal (best accuracy 0.84, which is labelling
      every pair different);
    - normalized-source embeddings at 0.08 give accuracy 0.93, kappa 0.73, 10/14 merged and
      70/72 apart;
    - 0.08 is within 0.01 of the best accuracy (0.94 at 0.03-0.05) and coarser than the hash,
      which the spec's "second, coarser view" asks for.
  - Math, 42 pairs, 10 same-method: weak. At 0.16, accuracy 0.79 and kappa 0.29, merging 3/10
    same-method pairs (best accuracy 0.81 at 0.14-0.18; labelling every pair different scores
    0.76).
- **Rejected.**
  - Exact-string or token-set identity: renaming defeats it.
  - Clustering raw-source embeddings: no signal, as above.
  - Counting strategies over all samples: incorrect samples are not strategies for the problem.
  - Fixing c by subsampling: it would discard most correct samples of strong checkpoints.

### D-051 Length control: log length as a covariate (ANCOVA with prompt and cell effects). ADOPTED
- RL changes output length, and most diversity metrics move with length. Shaib et al. 2024a
  call length an important confounder.
- **Model.** Per group and metric, on the paired prompt set: y_pc = a_p + b_c + g·x_pc + e,
  with x = log of the mean character length of the texts the metric saw. For strategy metrics
  that is the correct solutions' view; otherwise every sample's view.
  - g is the within-prompt, within-cell slope.
  - The length-controlled value of cell c is its raw mean minus g·(x̄_c - x̄), its expected
    value at the group's mean log length.
  - The bootstrap refits g on every resample. The report prints g with its CI, so a reader
    sees how much length moves each metric.
- **Guard.** The slope has (P-1)(C-1)-1 residual degrees of freedom. Below
  `aggregate.min_length_df` (10) the length-controlled value is n/a; a fit with 0 residual df
  matched the smoke data exactly and gave nonsense. With one cell it equals the raw value.
- **Rejected.**
  - Length-matched subsampling: with k = 16 per prompt, matching discards most samples. When
    RLVR shifts the whole length distribution there is little common support, so the matched
    sets would describe atypical outputs of every checkpoint.
  - Dividing by length: it assumes the metric is proportional to length, which distinct-n
    and Vendi are not.

### D-052 The metrics stage: `python -m homog.metrics`, resumable like verification. ADOPTED
- **Layout.** It reads `<root>/<run>/` and, for code and math, `<root>/verdicts/<run>/`. It
  writes `<root>/metrics/<run>/<model>/<task>/<decoder>/shard_NNNN.jsonl`: one record per
  prompt with every metric, the sample indices used, lengths, counts and cluster labels,
  plus a manifest.
  - `metrics` and `embeddings` join `verdicts` and `reruns` as reserved run names.
- **Resume, as D-043.**
  - Each shard records the sha256 of its generation shard and of its verdict shard, and is
    redone if either changes.
  - Code and math shards whose verdicts are missing or stale wait and are counted.
  - The fingerprint holds the task's metric settings, the embedder, classifier and tagger
    versions, the normalizer versions, the grading policy, and the generation and verdict
    fingerprints.
  - Different settings are refused unless `--recompute` deletes that unit's metric shards
    (embeddings stay cached).
- **CLI and report.** Filters are `--model/--task/--decoding/--limit`, plus `--dry-run`. Usage
  is logged to `usage.jsonl` (event `metrics`). The run ends with the report, which
  `scripts/summarize_metrics.py --metrics-dir … [--out-csv]` reprints.
- **Rejected.** Computing metrics inside verification: it would make verification need
  torch and the models, and every metric change would redo verification.

### D-053 Validation kit: 150 stratified pairs of correct solutions, two annotators, kappa. ADOPTED (the study itself awaits the author, Q-013)
- **Sampling** (`scripts/make_annotation_set.py`, `homog.analysis.annotation`).
  - Candidates are pairs of distinct correct solutions to one problem from one cell. Exact
    duplicates are left out; renamed copies stay in, since telling them apart is the test.
  - Strata are (lineage, stage). Strata take turns one pair at a time, so each gets an equal
    share and leftover share moves to the others. Within a stratum, problems take turns.
  - Seeded. Native formats by default; `--include-format-control` adds the format-control
    cells.
- **Files.** `annotator_<i>.csv` has pair_id, problem, sol_a, sol_b, same_strategy, notes, in
  shuffled order with A/B randomized and no stage shown. `key.csv` holds the hidden
  provenance. `GUIDELINES.md` defines "same strategy". `--domain math` builds the math set,
  needed given D-050's weak math calibration.
- **Scoring** (`scripts/score_annotations.py`).
  - Cohen's kappa for each pair of annotators (Cohen 1960, Educ. Psych. Meas. 20(1):37-46,
    doi:10.1177/001316446002000104).
  - The majority label: agreement with two annotators, strict majority with three or more.
    Disagreements are left out and counted.
  - For the AST hash and for the embedding at the configured threshold: accuracy, kappa and
    the confusion counts against the majority.
  - A threshold sweep, reported as in-sample sensitivity only, and a per-stage breakdown.
  - The calibration script uses the same scoring code.
- **Rejected.**
  - One annotator: no agreement measure.
  - Pairs across checkpoints: the metrics count within a cell.
  - Showing stage labels: annotators could anchor on "RL outputs look alike".

---

## B7. Making the Colab environment resolve again (2026-12-18)

### D-054 numpy is pinned to 2.3.5, the newest release vllm 0.34.0 accepts. ADOPTED (replaces D-022's numpy 2.4.6)
- **Problem** (OBSERVATIONS 2026-12-18). `requirements-colab.txt` did not resolve.
  `requirements-verify.txt` pinned `numpy==2.4.6`, but vllm 0.34.0 requires
  `mistral-common[image]>=1.13.0`, and both mistral-common 1.13.0 and 1.13.1 require
  `numpy>=1.25,<2.4` on Python <= 3.12. Colab runs Python 3.12 and this machine 3.11, so the
  notebook's `pip install -r requirements-colab.txt` would have failed.
- **Decision.** `numpy==2.3.5`, still pinned only in `requirements-verify.txt`.
  - 2.3.5 is the last 2.3.x release (PyPI, uploaded 2025-11-16). `uv pip compile` picks it
    when numpy is left free below 2.4.
  - It has cp311 and cp312 wheels for manylinux_2_28 x86_64 and macOS arm64, and requires
    Python >= 3.11.
- **The other pins accept it** (numpy ranges declared on PyPI):

  | Package | Declared numpy range |
  |---|---|
  | pandas 3.1.1 | >= 2.0.2 (Python < 3.14) |
  | thinc 10.0.0 | >= 1.21.0, < 3 |
  | blis 1.3.4 | >= 1.21.2, < 3 |
  | spacy 3.8.21 | >= 1.19.0 |
  | transformers 5.22.2 | >= 1.17 |
  | numba 0.65.0 (from vllm) | >= 1.22, < 2.5 |
  | torch 2.14.0, pyarrow 26.0.1, math-verify 0.9.0 | none declared |

- **Checked (2026-12-18).**
  - `uv pip compile requirements-colab.txt` succeeds for Python 3.11 and 3.12 on
    `x86_64-manylinux_2_28`. Wheels only (`--only-binary :all:`) it also succeeds on
    `x86_64-manylinux_2_35`, with the same versions.
  - Wheels only on `manylinux_2_28`, it fails, for a reason unrelated to numpy. llguidance
    1.7.x, a vllm dependency, ships its x86_64 wheel as `manylinux_2_31`. So Colab needs
    glibc >= 2.31. That is expected but UNVERIFIED until the first Colab run, which D-022
    already requires.
  - `uv pip compile requirements.txt` succeeds on this Mac for Python 3.11 and 3.12. With
    `--python-platform aarch64-apple-darwin` it needs `MACOSX_DEPLOYMENT_TARGET=14.0`, because
    uv's default target is macOS 13 and torch 2.14.0 ships only `macosx_14_0_arm64` wheels.
  - The local `.venv` (Python 3.11.15) now has numpy 2.3.5, and `uv pip check` is clean.
    pandas, pyarrow, torch, spaCy with `en_core_web_sm`, and math-verify import and run with
    RuntimeWarnings raised as errors (no ABI warning). The offline tests pass: 163 passed, and
    1 skipped (the Linux-only `RLIMIT_AS` test). ruff is clean.
- **No sampling path changes.**
  - The HF backend samples with `torch.multinomial` under a seeded `torch.Generator`. vLLM
    samples in torch.
  - numpy only post-processes the returned log-probs (entropy, `.npz` storage) and draws the
    bootstrap resamples.
  - A fingerprint of those outputs is bit-identical under 2.4.6 and 2.3.5. It covers seeded
    `Generator.multinomial` draws as in `passk` and `diversity_summary`, `topk_token_stats`
    entropies and their float16 storage, and `bootstrap_pass_at_k`.
  - So the smoke outputs computed under 2.4.6 stay valid. No study results exist yet.
- **Rejected.**
  - A range instead of a pin (`numpy<2.4`, or no numpy line, leaving it to vllm). It breaks
    the exact-pin rule, and the local and Colab environments could drift apart (D-022).
  - Pinning mistral-common below 1.13.0 to keep numpy 2.4.6. vllm 0.34.0 itself requires
    mistral-common >= 1.13.0, so it does not resolve.
  - Allowing pre-releases (uv's hint names mistral-common 2.0.0rc1). That would put a release
    candidate in a pinned research environment.
  - Separate numpy pins for local and Colab, by environment marker or a second pin in
    `requirements-colab.txt`. That gives two pins in two files, and the CPU fallback and GPU
    path would run different numpy (D-022).
  - Forcing 2.4.6 with a uv `--override` or `pip install --no-deps`. It installs a
    combination mistral-common declares unsupported, and the notebook uses plain pip.
  - Upgrading vllm. Its pin fixes torch, transformers and the vLLM API checked in D-034, so
    that is a larger change than this fix.

## B8. Decisions made while building the Colab driver, the job queue and the pilot (2026-12-18)

The notebooks install `requirements-colab.txt`, which resolves only with D-054's numpy pin (B7).

### D-055 A job queue on Drive drives every Colab session. ADOPTED
- **Shape.** Three YAML files in `<output_root>/queue/`: `jobs_todo.yaml` (in run order),
  `jobs_done.yaml` (host, GPU, wall time, attempts) and `jobs_failed.yaml` (exit code, the last
  error line, the last 40 log lines, the log's path). One job is one stage CLI call for one
  model of one experiment: generate (one model load covers all its tasks and decoders), then
  verify, then metrics, each waiting for the one before. `python -m homog.jobs seed` adds an
  experiment's missing jobs (idempotent), `run --resource gpu|cpu` runs them, `status`, `retry`
  and `unlock` manage them. `queue` is a reserved run name, like `verdicts` (D-052).
- **Why it is safe without real locking.** Every stage is resumable and idempotent (D-039,
  D-043, D-052), so a job only has to reach one clean exit. A job is done when its subprocess
  exits 0; metrics jobs pass the new `--require-complete` (exit 3 while shards wait for
  verdicts). A session that dies leaves its job in todo, and the next run resumes it from its
  shards. Each file is written atomically, done/failed before todo, and loading resolves a
  job found in two lists (done beats failed beats todo). Drive gives no locking across
  machines, so the `.lock` file is exact only within one VM. A lost update can at worst send
  a finished job back to todo (it reruns as a no-op) or drop one (the next `seed` re-adds it).
- **Leases.** The runner writes `queue/leases/<job>.json` and refreshes its heartbeat every
  60 s. Another machine treats the lease as live for 15 min after the last heartbeat; on the
  same machine it is live while its pid runs. The runner skips leased jobs and runs the next
  one. If nothing else is left, it waits up to 20 min. `unlock` frees a dead session's lease
  at once.
- **Failures.** A non-zero exit is retried once at the front of todo, then moves to failed. Its
  dependents are reported as blocked, transitively. Two failures in a row stop the runner,
  since the environment is then likely broken (each failed generate attempt costs a model
  download and load). `retry` moves failed jobs back to the front.
- **GPU vs CPU.** Generate jobs need a GPU (vLLM, or transformers on CUDA). Verify and metrics
  run anywhere. `run_colab.ipynb` runs the GPU jobs, then the CPU jobs; `cpu_stage.ipynb` runs
  only CPU jobs on a CPU runtime, and both can be open at once.
- **Notebooks.** They only set up the runtime and call `homog` commands. Two cells hold inline
  code because the repo is not cloned yet when they run. The GPU check runs first, so a T4
  fails before the pip install; the runner applies the full policy (D-058) again. The clone
  passes `GITHUB_TOKEN` as a one-off `http.extraheader`, so the token is never in the URL,
  `.git/config` or the output (printed output is redacted too).
  `HF_TOKEN` goes into the jobs' environment only. Everything that matters is on Drive:
  shards, verdicts, metrics, the queue, logs, usage.jsonl and the report. `/content` holds
  only the clone, the pip environment and the HF cache, all rebuilt on the next run. `SEED`
  in the parameter cell is the one edit, made once when the main run is approved.
- **Rejected.**
  - Status fields in a single YAML file: every heartbeat and transition would rewrite the one
    file both sessions read.
  - SQLite on Drive: its locking is unsafe on network and FUSE file systems.
  - A per-run notebook with cells to edit: the brief asks for none.
  - Auto-retrying failed jobs forever: a deterministic failure (for example out of memory)
    would burn a model load each time.

### D-056 A task can override the experiment's `max_new_tokens`. ADOPTED
- The pilot spec asks for 1024 new tokens, 2048 for math. `TaskRef.max_new_tokens` overrides
  the experiment's value for that task; `max_model_len` still caps it.
- The unit fingerprint records the effective budget. Without an override it equals the old
  value, so existing runs (smoke, throughput) resume unchanged. Truncation reruns (D-045)
  build fresh task entries, so their budget still applies.
- Rejected: two pilot experiments, math and the rest, which would mean two run names and two
  loads per model.

### D-057 Pilot and main configs, the pilot report and the units projection. ADOPTED (main awaits the pilot, Q-009)
- **Placement.** `configs/experiments/pilot.yaml` and `configs/experiments/main.yaml`, not the
  spec's `configs/pilot.yaml` and `configs/main.yaml`. CLAUDE.md keeps one YAML per experiment
  in `configs/experiments/`, and the stage CLIs find the registries at the YAML's `../..`.
- **Pilot.** `olmo3_7b_instruct/sft` and `/rlvr`; a seeded 40-prompt subset per task (after
  the few-shot exemplars are removed); k = 16; native decoding; 1024 new tokens, 2048 for
  math. That is 8 shards and 5,120 samples, and it replaces Q-009's throughput run.
- **Main.**
  - Core checkpoints are the stages of the required lineages: the Olmo 3 Instruct chain
    (base, Think-SFT, SFT, DPO, final) and the Tulu 3 chain (base, SFT, DPO, final).
  - All tasks in full (161 + 375 + 497 + 100 prompts), k = 16, native and deployed: 432
    shards, 326,304 samples. `max_new_tokens` is null (Q-001, D-045).
  - Left out: RL-Zero Code/Math, a required lineage, but blocked by Q-011 (their chat
    templates do not take our prompts). Also left out: the RQ3 `step_` checkpoints, the RQ5
    grid, RQ2's k = 64 subset and the format control. These get their own configs once the
    budget is known, so a cut never needs a config edit mid-run.
- **Tulu's deployed decoding stays T 0.6 / top_p 0.95 (D-025).** The spec said to use the
  model card's recommendation if one exists; none does. Checked on the Hub on 2026-12-18 at the
  pinned SHAs:
  - The SFT and DPO cards have no sampling settings.
  - The final card's only temperature is "Generation Temperature: 1.0", listed under "PPO
    settings for RLVR". It is a training setting.
  - `generation_config.json` ships T 0.6 / top_p 0.9 for all three. Use it as a footnote, or
    as a sensitivity run on the final model if the budget allows.
- **Report** (`scripts/pilot_report.py` over `homog.analysis.pilot_report`). Per checkpoint x
  task:
  - pass@1 and pass@16 (D-044, D-045);
  - Vendi and the strategy counts (AST and cluster for code, cluster for math, NoveltyBench
    classes), raw and length-controlled (D-051);
  - mean token entropy;
  - mean length and the share of samples at the cap;
  - tokens/s, generation hours and units.
  Each checkpoint's difference from the first model comes with a paired percentile bootstrap
  over prompts. The strategy and diversity differences reuse D-051's estimator, now exposing
  its draws. A `*` marks a CI that excludes 0. Units sum the usage log's estimates and price
  unpriced GPU events from compute.yaml. They undercount (no setup, idle or killed sessions).
- **Projection** (`homog.analysis.projection`): hours = samples x tokens per sample /
  tokens per second, plus one load per model. Units = hours x the GPU's rate.
  - **Lengths** come from the same checkpoint in the pilot, else the range over the pilot's
    checkpoints, capped at the target's budget. A sample cut at the pilot's cap is
    open-ended: the low estimate keeps it at the cap, the high one runs it to the target's
    budget.
  - **Throughput** is measured per task and GPU. A GPU the pilot did not use is scaled by the
    spec-sheet ratios of dense bf16 throughput and memory bandwidth, which bound the range.
    The specs were checked on 2026-12-18 and live in `compute.yaml`: L4 121 TFLOPS / 300 GB/s;
    A100 40GB SXM4 312 TFLOPS / 1,555 GB/s. The ratio is 2.58-5.18, around the 3.16 ratio of
    their unit rates. So the specs alone cannot say which GPU is cheaper per token.
  - **Load overhead** is the pilot's mean of process wall minus generation wall.
  - **Verification and metrics** scale the pilot's time per sample and per prompt (rough).
  - **Known biases, printed with it.** Throughput was measured at the pilot's caps, and the
    long tail at 4096 lowers it. Deployed outputs are assumed as long as native ones. Base,
    Think-SFT and Tulu are assumed as long as the pilot's Olmo checkpoints, and Tulu as fast.
- **Rejected.**
  - A point estimate, which hides the censoring at the pilot's cap.
  - Running the pilot on both GPUs, which doubles its cost. The ratio range is reported
    instead, and a measured rate replaces it as soon as a session runs on the other GPU.

### D-058 7-8B jobs refuse a T4 (and any GPU without bf16 or room), with the reason. ADOPTED
- **Rule** (`homog.jobs.gpu`). A 7-8B generation job needs compute capability >= 8.0 and at
  least 20,000 MiB. vLLM runs bf16 only from 8.0, and the bf16 weights alone take about
  15-16 GB. The T4 (7.5, 15,360 MiB) is named in the message. The L4 (23,034 MiB, 8.9) and the
  A100 pass.
- **Where it applies.** The notebook's first cell refuses a T4 or no GPU before setup. The
  runner checks again before each 7-8B job and leaves the jobs in todo.
- **Rejected.**
  - fp16 on the T4: it changes the numerics of the distribution we measure.
  - Quantization: forbidden by CLAUDE.md.
  - CPU offload: far too slow, and still fp16 on a T4.

## B9. The budget after the pilot (2026-12-20)

### D-059 Fit about 97 units: four staged configs, contributions first, and the cuts below. ADOPTED (the author, 2026-12-20)
- **Adopted** by the author on 2026-12-20 ("Adopt D-059"). Implemented in D-060. The RQ5
  grid left open below is D-061.
- **Why.**
  - The pilot (OBSERVATIONS 2026-12-20) projects `main.yaml` at 66-161 A100 units for
    generation alone (53-261 on an L4). About 97 units are left: 100 minus the pilot's 2.1
    logged units and its unlogged setup.
  - Main also holds none of the contributions. Q-009 puts RQ3 and the RQ5 grid before the Tulu
    replication. Its RQ3 as written (8 step checkpoints, all prompts, both decoders) would cost
    112-152 units by itself.
- **Plan.** Prices are A100 units for generation and loads, from the pilot's measured rates.
  Ranges run from Instruct-SFT's lengths to Instruct's at the full budget, as in the
  projection.

  | Stage | Contents | Units |
  |---|---|---|
  | 1 `core` | Olmo Instruct-SFT, DPO, final; all prompts; native + deployed | 27-45 |
  | 2 `rq3` | `step_100`, `step_200`, `step_300`, `step_400`; native; 100 prompts per task | 8-10 |
  | 3 `rq5` | 3 extra decoders x Instruct-SFT, DPO, final; the same subset | 11-17 |
  | 4 `replication` | Olmo base (native + deployed), Think-SFT (deployed), Tulu x4 (deployed); MATH-500 at 200 | 14-35 |
  | | Total | 60-108 |

  - Hold a reserve of about 10 units on top, for per-session setup, shards lost to
    disconnects and D-045 reruns.
  - After stage 1, re-project from its own usage, which measures DPO and both decoders. Then
    size stages 2-4. Every finished stage is usable even if later ones never run (Q-009).
  - Stage 1 supplies RQ3's ends (DPO = step 0, final = step 450) and RQ5's native and
    deployed points, restricted to the subset's prompts.
  - Each subset is a seeded subset of its task: 100 prompts (all of NoveltyBench), and 200 for
    MATH-500 in stage 4. Paired comparisons use the prompts two cells share.
  - 60-108 A100 units is 11-20 A100 hours of generation, which fits before 2027-01-02 if
    A100s are available.
- **Cut order.** The first cut loses the least per unit saved. The plan above applies cuts 1-6.
  1. Run verify and metrics on a CPU runtime (`cpu_stage.ipynb`), not in the A100 session.
     Saves ~37 units and loses nothing.
  2. Drop k = 64 for RQ2 (Q-005). Saves 15-30 units. The crossover is then tested at k <= 16
     on all of MATH-500 and MBPP+, and a crossover beyond k = 16 stays invisible (stated as a
     limitation).
  3. Run RQ3 at 4 steps, native only, on 100 prompts per task. Q-009 planned 8 steps on all
     prompts with both decoders. Saves ~100-140 units.
  4. Drop Tulu's native decoder. Saves 12-38 units. Tulu keeps deployed, which is Karouzos et
     al.'s protocol, and the decoder contrast stays on Olmo (RQ5).
  5. Use a seeded 200 of MATH-500 in the replication-only cells. Saves 1.4-4.8 units per cell,
     10-33 over the seven cells.
  6. Drop Think-SFT's native decoder. Saves 3-10 units. Its own `generation_config.json`
     samples at T 0.6 / top_p 0.95 anyway.
  7. If the re-projection needs it, cut the RQ5 grid to 2 extra decoders. Saves 3-5 units.
  8. Drop Olmo base's deployed decoder. Saves 2-5 units.
  9. Run stage 1's deployed decoder on the 100-prompt subset only. Saves 10-17 units.
     Karouzos et al. already ran Olmo 3 at this setting, so adding Tulu is worth more than
     repeating their run in full.
  10. Last resort: drop Tulu, so RQ1 covers one lineage.
  - Cuts 7-9 bring the high end down to about 81 units.
  - Never cut:
    - Olmo Instruct-SFT, DPO and final, native, on all prompts (RQ2's power and RQ1's core);
    - k = 16;
    - bf16 (no quantization);
    - the full output budget (Q-012 option b).
- **GPU.** Use an A100 for every Olmo job. An L4 likely costs more per token: Q-007, and the
  pilot projection (L4 53-261 against A100 66-161 units).
- **Rejected.**
  - Running `main.yaml` as configured. It is over budget at its likely end and leaves nothing
    for RQ3 and RQ5, the contributions.
  - Capping output length, for example 2048 for math. 18.8% of the final model's MATH-500
    samples would be cut, biasing pass@k against it, and D-045's reruns would cost the saving
    back.
  - k = 8. It halves the cost but drops pass@16 and halves the samples the strategy counts
    rest on. Karouzos et al. also use K = 16.
  - An L4 to save units. For Olmo it is likely more expensive per token (Q-007).
  - Fewer prompts everywhere (say 200 per task). It weakens RQ2 most, where power matters.
- **Open (needs the author or a measurement).**
  - The RQ5 grid's decoders: settled by D-061 (adopted 2026-12-20). They are priced here as 3
    extra decoders on the subset, and high temperatures without min-p may run long.
  - The Colab CPU runtime's unit rate. It is not in `compute.yaml`.
  - The units Colab actually deducted for the pilot, to check the 5.4 units/h rate.

## B10. Implementing D-059 (2026-12-20)

### D-060 The staged configs, per-model decoders and the CPU stages off the GPU. ADOPTED
- **Configs** (`configs/experiments/`). `main.yaml` is deleted; it is in git history at
  12eecc1, and OBSERVATIONS 2026-12-20 projects it.

  | Config | Models, in run order | Decoders | Prompts per task | Samples |
  |---|---|---|---|---|
  | `core` | Instruct-SFT, DPO, final | native, deployed | all (1,133) | 108,768 |
  | `rq3` | `step_200`, `step_400`, `step_100`, `step_300` | native | 100 (NoveltyBench: its 100) | 25,600 |
  | `rq5` | final, Instruct-SFT, DPO | the D-061 grid | the same 100 | 57,600 |
  | `replication` | Tulu base, SFT, DPO, final; Olmo base; Think-SFT | Tulu and Think-SFT deployed; Olmo base both | all, MATH-500 200 | 93,632 |

  - All four share the seed, k = 16, `max_new_tokens: null` and `max_model_len` 4096.
  - RQ3 runs 200 and 400 first, so a curve exists if the budget stops after two. RQ5 runs the
    final model first, since RQ5 asks about the final model's collapse. The replication runs
    the Tulu chain first, since it is the new lineage.
- **Subsets.** `n_prompts` with `subset_seed` 0 everywhere, so rq3 and rq5 use the same 100
  prompts.
  - These 100 lie inside replication's MATH-500 200. `random.sample` draws k = 100 and
    k = 200 from the same pool sequence for populations up to 1,045, and a test pins this
    (`tests/test_tasks.py`).
  - All subsets lie inside core's full sets, so every stage pairs with core on shared prompts.
  - The pilot's 40 also happen to lie inside the 100 for all four tasks (checked on the real
    prompts). That is chance, not guaranteed: k = 40 uses `random.sample`'s other method.
- **Per-model decoders.**
  - A model entry may set `decoders:`, a subset of the experiment's list; validation refuses
    names outside it.
  - `ExperimentConfig.decoders_for(ref)` gives them in the experiment's order. Generation
    planning and the projection use it.
  - Verify and metrics find units on disk, so they need no change. The unit fingerprint does
    not include the model entry, so existing manifests stay valid.
- **CPU stages off the GPU session** (D-059 cut 1).
  - `run_colab.ipynb` has `CPU_STAGES_HERE = False`: it skips `run --resource cpu` and
    points to `cpu_stage.ipynb`.
  - `SEED` now lists `pilot.yaml` (done, a no-op) and `core.yaml`. The later stages are added
    after the re-projection.
  - Both notebooks print the report on `REPORT_CONFIG` (core) with the projection of
    `PROJECT` (rq3, rq5, replication) to `DRIVE_ROOT/reports/core_report.txt`.
- **Report** (`scripts/pilot_report.py`).
  - Any run can be the measured one. The default targets are now the three later stages.
  - Each decoder's section compares only the models that ran it, with the first of them as
    the baseline.
  - Without verdicts or metrics (the GPU session) it shows token entropy and the projection,
    and says the rest needs the CPU stage. The header is now `== Run: <name> ==`.
- **Rejected.**
  - Two replication configs (Olmo base native in its own config): a second model load, and
    one stage split over two runs.
  - Keeping `main.yaml` "for reference": a config that must never be seeded is a trap in a
    queue driven by `SEED`.
  - Enforcing the CPU-stage rule in the runner (refusing CPU jobs when a GPU is present): it
    would also block the small runs where the GPU session is the quicker place.

### D-061 RQ5 grid: min-p 0.1 at T 1.0, 1.5 and 2.0. ADOPTED (the author, 2026-12-20)
- **Adopted** by the author on 2026-12-20 ("Approve D-061"). `rq5` is still seeded only
  after the core stage's re-projection (D-059).
- **Decoders** (`configs/decoding.yaml`): `t10_minp01`, `t15_minp01`, `t20_minp01`. Each has
  top_p 1.0, no top-k and min_p 0.1.
  - With core's native (T 1.0, no truncation) and deployed (T 0.6, top_p 0.95), each of
    Instruct-SFT, DPO and the final model has five decoders on the same 100 prompts per task.
- **Why these.**
  - RQ5 asks whether decoding can win back the diversity a stage lost, and at what quality
    cost. That needs temperatures above 1, with a guard on quality.
  - min-p is the guard the brief names. At T 1.0 it measures what the guard alone costs in
    diversity. At 1.5 and 2.0 it measures how much the temperature buys back.
  - Temperature is applied before min-p (vLLM 0.34, D-033). So min_p 0.1 keeps the tokens
    whose T = 1 probability is at least 0.1^T of the top token's: 10% at T 1.0, 3.2% at
    1.5 and 1% at 2.0.
- **Cost risk.** The hot decoders may write longer than the core decoders, so stage 3 could
  exceed D-059's 11-17 units.
  - The final model runs first. After its job, the report on `rq5` shows the lengths and cap
    shares per decoder.
  - If `t20_minp01` runs long, drop it from `rq5.yaml` before the next model. D-059's cut 7
    (2 extra decoders) already covers this.
- **Rejected.**
  - High temperature without min-p (e.g. T 1.5, top_p 1.0). Degenerate text rarely emits EOS
    and runs to the ~3,900-token budget. At the cap on the 100-prompt subset that is about
    25M tokens, roughly 25 A100 units per checkpoint, for a result (incoherent text) known in
    advance.
  - A top-p axis instead of min-p. Deployed already covers top_p 0.95, and the brief names
    min-p.
  - min_p 0.05. It is weaker protection at high T, and it gives fewer points per unit than a
    third temperature.
  - The grid on the base and Think-SFT too. That is 6 more cells, and D-059 runs RQ5 on
    Instruct-SFT, DPO and the final model only.

## B11. The full experiment set and its queue (2026-12-20)

### D-062 The full experiment set, contributions first: main, rl_trajectory, decoding_sweep, think, in one ordered queue. ADOPTED (the author, 2026-12-20; supersedes D-059's stage sizes and D-061's grid)
- **Adopted** by the author on 2026-12-20, who chose "Spec, contributions first". This means the
  spec's files, grid and sizes, with RQ3 and RQ5 moved up to run right after the Olmo core grid.
- **Configs** (`configs/experiments/`; D-059's `core`, `rq3`, `rq5` and `replication` are
  deleted, and are in git history at 6ba0907).

  | Config | Models | Decoders | Prompts per task | Samples generated |
  |---|---|---|---|---|
  | `main` (run `core`) | Olmo base, SFT, DPO, final; Tulu base, SFT, DPO, final; RL-Zero-Code (code tasks), RL-Zero-Math (MATH-500) | native, deployed (RL-Zero: native) | all (1,133) | 306,576 |
  | `rl_trajectory` | DPO (step 0), 6 RL branches (D-065), final (step 450) | native | 150 (NoveltyBench: its 100) | 52,800 (DPO and final copied, D-063) |
  | `decoding_sweep` | Olmo final, SFT, DPO, base | `t06`, `t08`, native, `t12`, `t15_minp01` | the same 150 | 140,800 (native copied) |
  | `think` (optional) | Think-SFT warm start (D-029), Think-SFT, Think-DPO, Think (raw_chat, D-064) | native | all | 72,512 |

  - All four share seed 20261130, k = 16, `max_new_tokens: null` and `max_model_len` 4096.
  - `main.yaml` keeps the run name `core`. It has D-059's core settings, so shards already on
    Drive stay valid and count as done.
- **Decoders** (`configs/decoding.yaml`). The sweep is the spec's grid: T 0.6, 0.8, 1.0 and
  1.2 with no truncation (`t06`, `t08`, `native`, `t12`; top_p 1.0, top_k 0, min_p 0), plus
  min_p 0.1 at T 1.5 (`t15_minp01`).
  - `t10_minp01` and `t20_minp01` (D-061) are removed.
  - `t06` is not `deployed`: deployed adds top_p 0.95.
- **Queue** (`configs/queue.yaml`). Seven groups, each an experiment with optional model and
  decoder filters, in this order:
  1. `olmo_core_native`
  2. `rl_trajectory`
  3. `decoding_sweep`
  4. `tulu_core_native`
  5. `rlzero`
  6. `core_deployed`
  7. `think` (optional)

  Superseded 2026-12-20 by D-069's order: both RQ1 chains and RL-Zero first, then the
  contributions.
  `python -m homog.jobs seed --plan configs/queue.yaml [--group G] [--prune]` puts the todo
  list in this order. Jobs already queued keep their attempt counts. With `--prune`, queued
  jobs the plan no longer has (D-059's `core.yaml` jobs) are dropped.
  - A model's decoders split into a GPU generate job and a CPU copy job (D-063).
  - Job ids carry the decoders when they are a subset, e.g.
    `core/generate/olmo3_7b_instruct/sft@native`.
  - A cell queued twice is an error.
  - Each generated job gets a verify, a check (D-066) and a metrics job.
  - In all: 146 jobs (38 generate, of which 6 are copies; 38 verify; 32 check; 38 metrics).
- **Budget.** Projected with the pilot's A100 rates (status.py, D-067; ranges run from
  Instruct-SFT's lengths to Instruct's):

  | Group | A100 units | Cumulative |
  |---|---|---|
  | `olmo_core_native` | 13.6-39.2 | 13.6-39.2 |
  | `rl_trajectory` | 9.0-21.9 | 22.6-61.1 |
  | `decoding_sweep` | 20.6-55.0 | 43.2-116.1 |
  | `tulu_core_native` | 13.6-39.2 | 56.8-155.3 |
  | `rlzero` | 3.6-9.9 | 60.4-165.2 |
  | `core_deployed` | 27.2-78.4 | 87.6-243.6 |
  | `think` | 13.6-39.2 | 101.2-282.8 |

  - The whole set does not fit the ~97 units left, at either end. The contributions (RQ3, RQ5)
    and RQ1/RQ2 on Olmo land within 43-116 units.
  - The queue runs in plan order, so **cuts come from the end of the plan**:
    1. `think`;
    2. `core_deployed` (Karouzos et al. already ran Olmo 3 at T 0.6 / top_p 0.95);
    3. RL-Zero;
    4. Tulu.

    D-059's finer cuts (MATH-500 at 200 in replication cells, fewer sweep decoders) are not
    applied in the configs. They stay available if the re-projection after the Olmo core
    asks for them.
  - D-059 cut 1 (verify and metrics on a CPU runtime) and the A100 preference stand.
- **Rejected.**
  - The spec's literal order (Tulu and RL-Zero before the trajectory and sweep). At the high
    estimate the budget runs out before the contributions.
  - Keeping D-059's sizes (4 steps x 100 prompts, the D-061 grid). The spec asks for 6 steps,
    150 prompts and the T grid, and the author chose the spec.
  - One experiment for everything. Each RQ keeps its own run name and prompt set, and the
    queue plan orders the cells.

### D-063 Samples another run already drew are copied, not regenerated. ADOPTED
- **What.** An experiment's `reuse:` lists decoders to take from another experiment's run.
  `rl_trajectory` and `decoding_sweep` take native from `main.yaml`. Copied cells:
  - the trajectory's DPO and final;
  - the sweep's native on all four stages.

  That is 52,800 samples not regenerated.
- **When a shard is copied.** The source unit's fingerprint must match the target's in
  everything but prompt ids, prompt count and shard size:
  - backend, model id, resolved SHA, prompt format, prefill, format spec, few-shot prefix hash;
  - task, split, decoder;
  - k, max tokens, max_model_len, seed, entropy settings and dtype.

  The source's complete shards must also hold every prompt of the target shard.
  - Per-prompt seeds depend on the base seed, task, prompt id and decoder. So the copied
    samples were drawn with the very seeds this run would use.
  - Otherwise the shard is generated as usual.
- **Records.**
  - `reused_from` gives the source experiment, run fingerprint, shard and token-stats row.
    Per-token arrays are copied to the new rows.
  - The usage log marks copied shards. The projection and units used skip them.
- **Jobs.** A copied cell is its own CPU job with `--reuse-only`, after the source's generate
  job. It never loads a model: if any shard cannot be copied, it fails and says why.
  - Seeding checks the shared settings and, per task, that the source runs the same split and
    output budget, and either every prompt or exactly the same selection.
  - A plan that could not copy therefore fails at seed time, not on Colab.
- **Rejected.**
  - Symlinks or reading another run's directory at verify time. Every stage finds units per
    run, and a run that points into another breaks the fingerprint guard and resumability.
  - Regenerating. It costs roughly what the six trajectory branches cost, for samples that
    already exist.
  - Copying record by record without a fingerprint check. It would silently mix settings.

### D-064 `raw_chat`: the raw task text in the checkpoint's own template, graded after its reasoning (RL-Zero and the Think chain). ADOPTED (the author's Q-011 choice, 2026-12-20)
- **Adopted.** The author chose "Own domain, own template" for RL-Zero (Q-011 option a).
- **Format.**
  - The task's text is the only user message, rendered by the checkpoint's own chat
    template: no instruction, prefill or response prefix, and no stop strings besides EOS.
    `configs/prompts.yaml` has `raw_chat: {user: "{prompt}"}` per task.
  - Records store `reasoning_close` (`</think>`) and `reasoning_open`, which is whether the
    rendered input ends inside an open `<think>` block.
- **Grading.**
  - The answer region is the text after the last `</think>`. If the input opened a block and
    the model never closed it, the sample has no answer: `truncated_no_answer` if cut
    (D-045), else an extraction failure.
  - Math gets one more extraction rule, for raw_chat only: the last complete `Answer: ...`
    line. RL-Zero-Math's template asks for that format. Boxed answers still come first.
  - Code is extracted as for chat.
  - Chat and base formats grade exactly as before, so the verifier version is unchanged.
- **Who.** A model entry's `tasks:` limits it to some of the experiment's tasks.
  - RL-Zero-Code on HumanEval+ and MBPP+.
  - RL-Zero-Math on MATH-500.
  - Think-SFT, Think-DPO and Think on all four tasks: their templates open `<think>`, where
    the chat format's code prefix would land. Superseded 2026-12-20 for the Think chain by
    D-070's `reasoning_chat` (the chat instruction, no prefix); RL-Zero keeps raw_chat.
- **Inputs, seen with `scripts/preview_inputs.py` on 2026-12-20.**
  - RL-Zero-Code: its default system prompt, the raw task, then
    `<|im_start|>assistant\n<think>`.
  - RL-Zero-Math: its "Solve the following math problem step by step ... Answer:" wrapper
    around the raw problem.
  - Think-SFT: its own system prompt, then `<think>`.
  - The preview now honours `tasks:`.
- **Caveats.**
  - RL-Zero and the Think chain see other prompts than the Instruct chain, so a comparison
    across them changes the format too (as for base models, Q-002).
  - The Think chain will often hit 4096 tokens (Q-008). Truncation is reported per cell.
- **Rejected.**
  - Dropping RL-Zero (Q-011 b).
  - RL-Zero on all four tasks: RL-Zero-Math's wrapper turns code and stories into "math
    problems".
  - Closing the think block for RL-Zero as for the Think-SFT warm start. RL-Zero was trained
    to reason from base, so closing it measures a mode it was never trained in.

### D-065 RQ3's six branches: step_050, 150, 200, 250, 300 and 400, run farthest-first. ADOPTED
- **Why.**
  - Branches exist every 50 steps (`step_050` .. `step_400`; `main` = step 450, D-019,
    snapshot in section D). The spec writes `step_XXXX`, but the Hub names have 3 digits.
  - Six even points in 0..450 are 64, 129, 193, 257, 321 and 386. The nearest branches are 050,
    150, 200, 250, 300 and 400.
  - With DPO as step 0 and the final model as 450, the curve has 8 points.
  - The six resolve on the Hub: `generate --dry-run` gave SHAs matching section D, e.g.
    step_050 = 79da5cf97ea7.
- **Order.** 250, 150, 400, 050, 300, 200. Each next branch splits the widest gap, so a cut
  at any point leaves the most even curve.
- **Rejected.** Front-loading early steps (050, 100, 150, ...) on the guess that early RL moves
  fastest. The spec asks for even spacing, and the farthest-first order reaches 050 fourth.

### D-066 Sanity checks after each model stop a lineage on a likely prompt-format bug. ADOPTED (thresholds PROVISIONAL)
- **What.** `python -m homog.checks --config X --model L/S [--decoding D]` runs as a CPU job
  after each generated model's verify. Copies are not checked again: their source's check
  covers them.
  - It reports, per task x decoder:
    - the empty-output rate (blank after grading);
    - the truncated rate;
    - the extraction-failure rate;
    - pass@1, and pass@k where the card reports k, with a 95% bootstrap CI over prompts.
  - It writes `<output_root>/checks/<run>/<model>.json`.
- **References** (`configs/checks.yaml`, keyed by model id and pinned revision). The numbers
  are read from each card at that revision.
  - Exact:
    - Olmo Instruct SFT, DPO and final on HumanEval+ and MBPP+;
    - Tulu SFT, DPO and final on HumanEval+ pass@10.
  - Loose:
    - Olmo Instruct's "MATH" row (whether it is MATH-500 is UNVERIFIED);
    - Olmo base's HumanEval and MBPP (not the plus versions);
    - Tulu's MATH "4 shot CoT, Flex".
  - None: Llama 3.1 base (its card's code and math rows are for the instruct model), RL-Zero
    (no table), the Think chain (long reasoning, Q-008) and the RL steps.
- **Rules.**
  - pass@k warns when |ours - card| > 0.05 (loose: 0.10). It stops when the CI's upper end
    is more than 0.15 below the card (loose: 0.25).
  - Empty or extraction-failure rates of 50% or more stop. Lower warning levels: 2% empty,
    5% truncated, 5% extraction failures.
  - A cell with fewer than 20 prompts (a `--limit` run) never stops.
  - Calibration on the pilot: native Instruct-SFT HumanEval+ 0.589 against the card's 0.698
    would warn and not stop. The other pilot cells would pass. The cards do not state their
    decoding, and they recommend T 0.6 / top_p 0.95, while native is T 1.0.
- **Stop.**
  - The check exits 3. The runner then:
    - marks the check done;
    - records the stop in `queue/stops.yaml` (lineage, check job, time, reasons);
    - prints a loud message;
    - holds the lineage's generation jobs not yet started. Verify, check and metrics still
      run.
  - `python -m homog.jobs unstop LINEAGE` releases it. The lineage is the registry's:
    `olmo3_7b_instruct` covers the Olmo chain, the RL steps and the sweep.
  - The GPU session can run ahead of the CPU checks, and a stop holds only jobs not yet
    started. Run `cpu_stage.ipynb` alongside the GPU session.
- **Rejected.**
  - A fixed pass@1 floor: base models and RL-Zero vary too much.
  - Stopping the whole queue: one lineage's format bug says nothing about the others.
  - Checking at the deployed decoder only: native runs first, and the first model should
    catch the bug.

### D-067 `scripts/status.py` shows the budget: jobs, units used, the projection, and a loud warning. ADOPTED
- **What.** `python scripts/status.py [--plan configs/queue.yaml] [--used U] [--budget B]
  [--gpu NAME]` (`homog.analysis.budget`) prints, per plan group:
  - generate jobs done/total, CPU jobs done/total, samples left;
  - projected units per GPU (A100 first, the reference: Q-007, D-059);
  - cumulative units on the reference GPU, and whether the group fits.

  Then units used, the budget left (`compute.yaml` `budget_units: 100`) and the projection for
  what is left. A banner of `!` marks when the projection may exceed the budget, naming the
  group where it runs out at the high and the low estimate. `--config X.yaml` adds D-045's
  truncation view as before.
- **Units used.** Model loads plus generated shards from `usage.jsonl`: a lower bound, since
  setup and idle time are not logged. `--used` takes Colab's own figure instead.
- **Projection.**
  - Throughput per task comes from this Drive's own generated shards, else the pilot prior
    in `compute.yaml` (A100, per task). It is scaled to other GPUs by spec ratios.
  - Sample lengths come from the same model, task and decoder if measured; else the same
    checkpoint at another decoder; else the prior's SFT-to-RLVR range, widened by other
    measured checkpoints.
  - Samples left come from the manifests. Each job adds one load (3.2 min, the pilot's).
  - CPU jobs are not priced: the CPU runtime's rate is unknown (D-059 open).
- **Rejected.** A fixed number of units per sample: lengths differ 2-3x between checkpoints
  (the pilot).

### D-068 A CPU smoke copy of the whole queue. ADOPTED
- **What.** `python -m homog.jobs smoke --plan configs/queue.yaml --dir outputs/smoke_queue
  --limit 2` writes a CPU copy of every config to `<dir>/configs/`, then seeds its queue in
  `<dir>/out/queue`. `python -m homog.jobs --output-root <dir>/out run --resource cpu` then runs
  all 146 jobs.
  - Every stage is `Qwen/Qwen2.5-0.5B-Instruct` at its pinned revision, with
    `label: smoke-<lineage>-<stage>` (new on `StageEntry`) so outputs stay apart.
  - Formats, prefills and RL steps are kept.
  - The backend is transformers, on CPU in float32, with 48 new tokens.
  - Subsets and per-task budgets are dropped. With `--limit 2` a subset's first 2 prompts
    differ from the full task's, so the copies would find nothing (seen in the first
    attempt).
- **Covers.** Plan order, dependencies, copies, verify, checks, stops and metrics, end to end.
  - **Does not cover:**
    - the real templates (preview_inputs does);
    - vLLM;
    - real throughput;
    - an open `<think>` block: Qwen's template opens none, and the unit tests cover it.
- **Rejected.**
  - A plan dry run only: it runs no job.
  - The fake executor only: the tests already do that, and the acceptance asks for a real run.

## B12. Think-SFT in RQ1's main chain (2026-12-20)

### D-069 Think-SFT is a stage of RQ1's main chain; the queue runs both RQ1 chains first. ADOPTED (the author, 2026-12-20; supersedes D-062's order and Q-008's proposal)
- **The author's decision**, 2026-12-20, answering "Where should the Think-SFT warm start run?"
  with neither option offered: "Think-SFT is a stage of RQ1's main chain, so move it into the
  paper-critical block."
- **Evidence for the warm start** (D-029), re-read on 2026-12-20:
  - Olmo 3 technical report, Team Olmo, arXiv 2512.13961v2 (revised 14 Apr 2026). Sec. 5.2.2
    "Curating Dolci Instruct SFT", paragraph "Starting from Olmo 3 Think SFT" (PDF p. 57): the
    SFT stage of Olmo 3 Instruct is trained starting from the Olmo 3 Think SFT model, as in its
    Figure 2, to give it a "warm-start".
    <https://arxiv.org/html/2512.13961v2#S5.SS2.SSS2.Px3>
  - The same report, Sec. 5.5 key findings, "Starting from the Olmo 3 Think SFT is helpful"
    (PDF p. 61). It adds that Instruct SFT checkpoints give succinct answers with no remnants
    of thinking traces. <https://arxiv.org/html/2512.13961v2#S5.SS5.SSS0.Px1>
  - Karouzos, Tan & Aletras, arXiv 2604.16027 (v1, 17 Apr 2026), Sec. 3.1 "Models and training
    lineages": Instruct's SFT initializes from Think-SFT. <https://arxiv.org/html/2604.16027#S3.SS1>
  - Conflict, unchanged: the Hub card metadata of `allenai/Olmo-3-7B-Instruct-SFT` gives
    `base_model: allenai/Olmo-3-1025-7B`.
- **RQ1's Olmo chain has 5 stages**: base -> Think-SFT -> Instruct-SFT -> Instruct-DPO ->
  Instruct, native decoding. Its SFT step splits into two transitions, base -> Think-SFT and
  Think-SFT -> Instruct-SFT (D-071). `models.yaml` records the order as `chain:`.
- **Think-SFT runs in `main.yaml`** (run `core`), native only, on the core tasks. It gets no
  deployed or sweep pass unless budget is left at the end; that pass would add `deployed` to
  its `decoders:` in `main.yaml`. Its handling is D-070.
- **Queue order** (`configs/queue.yaml`):
  1. `olmo_core_native`: base, Think-SFT, Instruct-SFT, Instruct-DPO, Instruct;
  2. `tulu_core_native`;
  3. `rlzero`;
  4. `rl_trajectory`;
  5. `decoding_sweep`;
  6. `core_deployed` (without Think-SFT);
  7. `think` (optional): the Think chain's Think-DPO and Think only (D-070).
- **Budget after reordering** (status.py, pilot prior, A100 40GB; reasoning cells priced from
  the prior's high end to their cap, D-070):

  | Group | A100 units | Cumulative | L4 units |
  |---|---|---|---|
  | `olmo_core_native` | 23.4-81.8 | 23.4-81.8 | 20.3-105.5 |
  | `tulu_core_native` | 13.6-39.2 | 37.0-121.0 | 10.5-62.8 |
  | `rlzero` | 9.9-54.2 | 46.9-175.3 | 7.8-88.2 |
  | `rl_trajectory` | 9.0-21.9 | 55.9-197.2 | 6.5-33.7 |
  | `decoding_sweep` | 20.6-55.0 | 76.5-252.1 | 16.2-88.7 |
  | `core_deployed` | 27.2-78.4 | 103.7-330.6 | 21.1-125.7 |
  | `think` (optional) | 19.6-85.2 | 123.3-415.8 | 19.6-85.2 (on A100) |

  - Think-SFT alone is about 9.8-42.6 of `olmo_core_native` (from the prior's lengths up to
    every sample at its cap, at MATH-500's throughput).
  - `rlzero` rose from 3.6-9.9 (D-062) because RL-Zero's raw_chat cells are now also priced
    as reasoning cells. Nothing measures their lengths yet.
  - Against the 100 units: at the high estimate the budget runs out inside `tulu_core_native`;
    at the low estimate everything through `decoding_sweep` fits (76.5) and `core_deployed`
    does not. With this order, RQ3 and RQ5 (the contributions, D-031) come after Tulu and
    RL-Zero, so at the high estimate they do not fit this month's units. The first Think-SFT
    shards will replace the cap-based range with measured lengths.
- **Rejected.**
  - Think-SFT in the optional `think` group (D-062): RQ1's chain would be incomplete unless
    budget remained.
  - A Think-SFT pass with the think block closed at once (Q-008's proposal, implemented
    2026-11-30): it measures a format the checkpoint was not trained to answer in, not the warm
    start Instruct-SFT is trained from.
  - Keeping D-062's order (the contributions right after the Olmo core): the author put both
    RQ1 chains and RL-Zero first.

### D-070 Think-SFT reasons in a think block: `reasoning_chat`, own budgets and context, an A100, graded after `</think>`. ADOPTED (the author's handling, 2026-12-20)
- **Format `reasoning_chat`** (new; `PromptFormat`). It is the chat format's user message (the
  same instruction as Instruct-SFT/DPO/final) through the checkpoint's own template. It has no
  assistant prefix, because the code prefix would land inside the reasoning, and no stop
  strings, because they could fire inside it. Grading reads the text after the last
  `</think>`, like raw_chat (D-064).
  - Rendered with `scripts/preview_inputs.py` on 2026-12-20 (OBSERVATIONS). Think-SFT's
    template injects its default system prompt, and the generation prompt ends in `<think>`,
    so every input opens a reasoning block. A sample with no `</think>` therefore has no
    answer.
  - The closed-think prefill (`assistant_prefill: "\n</think>\n"`, Q-008) is removed.
- **Budgets** (`main.yaml`, new `ModelRef` fields; the model's own budget beats the task's and
  the experiment's):
  - `max_new_tokens`: MATH-500 4096; HumanEval+, MBPP+ and NoveltyBench 2048.
  - `max_model_len: 5120`. A 4096-token budget after MATH-500's longest input (827 tokens)
    needs 4,923 tokens of context. This is above D-012's 4096 for this model; it follows from
    the author's instruction of math 4096 new tokens.
  - Asymmetry to report: the other chat stages' code and open-ended budget is the context left
    after the input (up to about 3,990 tokens), so Think-SFT's 2048 is lower there.
  - The unit fingerprint records both numbers, so changing them later re-plans the cells
    instead of mixing budgets.
  - Truncation reruns (D-045) drop the model's own budgets and use the rerun budget.
- **A100** (`min_gpu_memory_gb: 32` on the model entry; new `Job` field). Olmo 3 7B needs
  512 KiB of KV cache per token, and an L4 holds about 11k tokens after the weights (Q-007),
  about two sequences at 5,120 tokens. An L4 session therefore leaves Think-SFT's generation
  job for an A100 session and runs the other jobs ("left for a larger GPU"). Its verify,
  check and metrics jobs wait for it as usual.
- **Truncation** (Q-001, D-045) is recorded per cell, as for every model. A sample cut inside
  the reasoning fails as `truncated_no_answer`, not as an extraction failure. The checks
  (D-066) report it as `in reasoning`, and count it as truncated, not empty. Empty now means
  "generated nothing, or finished with a blank answer", so long traces cannot stop the Olmo
  lineage.
- **Metrics** (`METRICS_VERSION` metrics-2; existing metric shards need `--recompute`):
  - Answer-level metrics (semantic, lexical, partition, strategy) read the text after
    `</think>`, as already done for raw_chat.
  - `token_entropy` is the mean over samples of each sample's mean renormalized top-20
    entropy (D-038). It covers the whole generated output, reasoning included, because the
    engine records it per generated token.
  - The appendix view that includes the reasoning: `full_distinct_1/2/3` and
    `full_compression_ratio` on the whole output, for every cell. Formats without a reasoning
    block use their graded text, so every stage of the chain is comparable. Settings are in
    `configs/metrics.yaml` `full_output`.
  - Not in the full view: self-BLEU and the POS templates, which are slow on traces of
    thousands of tokens, and embeddings, which the embedders truncate (D-047).
- **Projection** (D-067): a reasoning cell (raw_chat or reasoning_chat) that is not yet measured
  is priced from the prior's high length to its cap, at the slowest task's rate. A job that
  needs more memory than a GPU has is priced on the smallest projected GPU with enough, in
  that GPU's column too (`compute.yaml` gains `memory_gb`).
- **The Think chain** (optional `think.yaml`) moves from raw_chat (D-064) to reasoning_chat,
  with the same budgets, context and A100 rule. Its Think-SFT is not sampled again: the chain's
  analysis reads core's warm-start samples, which have the same checkpoint, format, decoder,
  budgets and seed. RL-Zero keeps raw_chat (D-064).
- **Rejected.**
  - raw_chat for Think-SFT: it would drop the instruction (boxed answer, markdown code block)
    that the other chat stages get, and add a format change to the base -> Think-SFT ->
    Instruct-SFT transitions.
  - Letting Think-SFT reason to its own 32,768-token limit (generation_config.json): beyond the
    budget and the KV cache.
  - Keeping 4096 context with math at 4096 new tokens: it does not fit any input.
  - Counting reasoning-truncated samples as empty: the check would stop the lineage for
    expected long traces.

### D-071 RQ1 analysis and figure: per-stage values and per-transition changes, 5 stages for Olmo. ADOPTED
- **What.** `homog.analysis.rq1` and `scripts/rq1_report.py --config configs/experiments/main.yaml
  [--config configs/experiments/think.yaml] [--decoder native] [--figure-metric M ...]`. There
  was no RQ1 analysis or figure before this.
  - For each lineage's `chain:` (`models.yaml`), domain and metric, it gives the raw and
    length-controlled value per stage (D-051) and the change at each transition, each with a
    95% paired bootstrap CI over prompts. It also gives each transition's share of the chain's
    whole change.
  - Olmo: base -> Think-SFT, Think-SFT -> Instruct-SFT, Instruct-SFT -> DPO, DPO -> Instruct.
    Tulu: base -> SFT -> DPO -> RLVR.
  - Domains pool their tasks (code = HumanEval+ and MBPP+), and prompts are paired across all
    stages of a chain.
  - A stage with no records yet is left out, and the transition across it is labelled
    `skipped`; it is never interpolated.
  - Outputs: `<output_root>/analysis/rq1/<decoder>/rq1_levels.csv`, `rq1_transitions.csv`,
    `rq1_<metric>.pdf` and `.png` (`analysis` is now a reserved run name).
- **Figure** (`homog.analysis.rq1_figure`). There is one column per domain.
  - Top row: each lineage per stage, with stages aligned by role (Base, Think-SFT warm start,
    SFT, DPO, RLVR).
  - Bottom row: the change at each kind of transition, with Tulu's single Base -> SFT step
    beside Olmo's two halves of it.
  - Static image, colors from the first categorical slots of the reference palette.
  - New pinned dependency: `matplotlib==3.11.2` (`requirements.txt`), imported only by the
    figure.
- **Records** are matched to stages by lineage and stage label, then by checkpoint. So the
  Think chain finds Think-SFT in core, and the CPU smoke (one tiny model for every stage) keeps
  stages apart.
- **Rejected.**
  - Per-task panels only: RQ1 is per domain. `summarize_metrics.py` still prints per task.
  - Unpaired per-stage means: a transition's CI must come from the same prompts on both sides.

## B13. Two platforms: the full scope on Modal and Colab Pro+ (2026-12-21)

### D-072 Full scope restored, split between Modal and Colab Pro+; equal budgets; one pinned environment. ADOPTED (the author, 2026-12-21; supersedes D-062's cuts and D-069's single platform)
- **The author's instruction**, 2026-12-21: "Restore the FULL scope; ignore my earlier cuts.
  Keep the equal-budget fix."
- **Queue** (`configs/queue.yaml`, each group with its platform):
  1. `olmo_core_native` (Colab): base, Think-SFT, Instruct-SFT, Instruct-DPO, Instruct;
  2. `tulu_core_native` (Modal);
  3. `rlzero` (Modal): Olmo 3 RL-Zero Code and Math, Olmo 3.1 RL-Zero Code and Math, each
     on its own domain's tasks in `raw_chat`, native (D-064);
  4. `rl_trajectory` (Modal): the six `step_XXX` branches; its DPO (step 0) and final
     points are copies of Colab's Olmo core (pending-copy);
  5. `decoding_sweep` (Modal): T 0.6, 0.8, 1.2 and min-p 0.1 at T 1.5 for Olmo base, SFT,
     DPO and final, 150 prompts per task. Its T 1.0 cells are the native config, so they are
     pending-copy too and are filled from Colab's Olmo core shards (D-063);
  6. `tulu_deployed` (Modal, `if_under_cap`): admitted only after the rest of the Modal share
     has finished, and only if it fits under the cap (D-075);
  7. `olmo_deployed` (Colab): the full grid, Think-SFT included;
  8. `think` (Colab): Think-DPO and Think (`reasoning_chat`; Think-SFT's samples are core's).
  Colab runs groups 1, 7 and 8 in that order, then any Modal job handed over (D-075). No
  Colab job depends on a Modal job (`plan.py` refuses such a plan), so Colab may start at any
  time.
- **Equal budgets**: `max_new_tokens` 2048 for HumanEval+, MBPP+ and NoveltyBench and 4096 for
  MATH-500, the same for every stage (base and Think-SFT included). They are set per task in
  all four experiment configs, and no model keeps a budget of its own. `max_model_len` 6144 =
  the longest input (Tulu base few-shot MATH-500, 1681 tokens) + 4096, rendered with
  `scripts/preview_inputs.py` on 2026-12-21 for every checkpoint and format, so no prompt
  loses budget to context (OBSERVATIONS 2026-12-21).
  - The question of whether truncation reruns may raise `max_model_len` above 4096 (D-045) is
    moot: every stage now runs at 6144, which leaves room for a 4096-token rerun of any
    prompt.
  - The run is still named `core`. Shards written under another budget fail the fingerprint
    check (`FingerprintMismatchError`) rather than mixing; move such a unit aside by hand.
- **RL-Zero "as originally planned"** = Olmo 3 Code and Math (D-064) plus the optional
  Olmo 3.1 Code and Math (D-026). All four were verified at their pinned SHAs with
  `scripts/verify_hub.py` on 2026-12-21.
  - **RL-Zero-Mix is blocked**: its config declares `Olmo2RetrofitForCausalLM` (model type
    `olmo2-retrofit`, transformers 4.54.0.dev0), which transformers 5.22.2 does not recognize
    (preview_inputs fails). vLLM 0.34.0 support is UNVERIFIED. It stays out until the stack
    supports it; its config is not patched.
  - **Risk to check after the first shards**: the Olmo 3.1 Code template asks for the
    solution "in form ```\npython\nCODE\n```", with `python` on its own line under the fence.
    If the model copies that, the extracted block starts with a bare `python` line, which
    fails as a NameError. That is a grading-only fix, made on CPU with `--recompute`.
- **One environment on both platforms**: the Modal image installs `requirements-colab.txt`
  (vLLM 0.34.0, torch 2.14.0, transformers 5.22.2) with pip on Python 3.12, Colab's Python
  (D-054). Every record logs its library versions, platform and GPU (D-073).
  - Modal's own client is not in that environment. Its SDK pins protobuf < 7, so it runs
    from its own install (`requirements-modal.txt`, D-076).
- **Each lineage stays on one platform**: Olmo Instruct, Think-SFT and the Think chain on
  Colab; Tulu and RL-Zero on Modal. The exceptions are the RL trajectory and the decoding
  sweep, Olmo checkpoints run on Modal and compared against Colab's Olmo core outputs.
  Their comparisons cross platforms (H100 or A100-80GB vs Colab's A100 or L4) with identical
  pins, seeds and settings. The `platform` and `gpu_name` of every record (D-073) let the
  analysis check for a platform effect.
  - A job Modal hands over to Colab (D-075) breaks this rule for its lineage. The records
    show where each shard ran.
- **Colab Pro+**: `budget_units` 600 in `compute.yaml` (was Pro's 100).
- **Rejected.**
  - Everything on Colab: the full set is about 130-500 A100 units, and its ~200 GPU hours
    at Colab's pace overrun the ARR deadline.
  - Everything on Modal: the full set's high projection is past $100.
  - Splitting a lineage's stages across platforms: RQ1's transitions would then compare
    GPUs as well as stages.
  - Per-model budgets (D-070's Think-SFT budget): base and reasoning stages would get more
    tokens than the others, which biases the length-dependent metrics.

### D-073 Every record and usage row says where it ran: `platform` and `gpu_name`. ADOPTED
- `GenerationRecord` schema 3 adds `platform` (colab, modal or local) and `gpu_name`
  (nvidia-smi). Every `usage.jsonl` row gets `platform`.
- `homog.platform.detect_platform`: `$HOMOG_PLATFORM` if set (the Modal image sets it), else
  Modal's or Colab's own environment variables (`MODAL_TASK_ID` / `MODAL_IMAGE_ID`,
  `COLAB_RELEASE_TAG` / `COLAB_BACKEND_VERSION`), else local.
- Colab units are counted from Colab's rows only. A row with no platform (before D-073) is
  Colab's.
- Modal jobs write their usage to `usage/modal/<job>__<stamp>.jsonl` (`$HOMOG_USAGE_FILE`),
  one file per container call, so parallel containers never append to one file.
- **Rejected**: inferring the platform from the hostname, which neither platform documents.

### D-074 Parallel-safe job claims; done only with complete manifests; Colab's GPU preference. ADOPTED
- **Claims** (`homog.jobs.claims`, replacing `lease.py`). A runner claims a job by creating
  `queue/claims/<job>/<generation>.json` with `O_CREAT | O_EXCL`. The file holds the
  session id, host, pid, GPU, the claim time and a heartbeat.
  - **Heartbeat** every 3 minutes. A claim with no heartbeat for 20 minutes is stale, and the
    next generation may take it. On the same host, a claim is live while its process runs.
  - **Settling on Drive**: a claim on a Drive mount is re-read after 20 s, because Drive
    syncs files between machines with a delay. A claim another machine replaced in that
    window is dropped.
  - **After winning a claim**, the runner reads the queue again and skips (and releases) a job
    another runner has just finished.
  - **A runner that loses its claim** (another session took a job it presumed dead) stops its
    subprocess and leaves the job to the new holder.
  - **Claim files are never deleted**. `python -m homog.jobs unlock JOB` writes a newer,
    released generation.
  - Tested with two concurrent CPU worker processes on 12 jobs: each job ran exactly once, and
    both workers took jobs (`tests/test_platforms.py`).
- **Done only when the outputs are complete** (`homog.jobs.complete`). An exit 0 counts only
  if every unit's manifest lists every planned shard with its files at the recorded sizes:
  generation for generate jobs, verdicts for verify jobs, metrics for metrics jobs, and the
  report for checks. Otherwise it is a failed attempt ("exited 0 but its outputs are
  incomplete"). A job is marked done before its claim is released.
- **GPU preference on Colab**: plan groups keep their order, and jobs moved over from Modal
  come last. Within a group, a GPU with at least 32 GB (an A100) takes the jobs only it can
  run (`min_gpu_memory_gb`) first, then the largest by planned output tokens (`est_tokens`,
  set at seed time: prompts x k x cap). A smaller GPU (L4) takes the smallest first.
  - This reading of "A100-only first" applies within each group, so Olmo core native still
    runs before the deployed grid. The alternative, A100-only jobs first across the whole
    queue, would run the optional Think chain before the RQ1 deployed cells.
- **A GPU runner takes only its platform's jobs** (`--platform`; detected, local counts as
  Colab). CPU jobs run on the Drive side whatever platform generated them.
- **A second user**: the notebooks' only per-user parameter is `DRIVE_ROOT`, the path of the
  shared folder's shortcut. Each user's own `HF_TOKEN`, `GITHUB_TOKEN` and, optionally,
  `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` come from that user's Colab secrets and are never
  printed. A preflight (`python -m homog.jobs.preflight`) runs before any claim. It checks:
  - the GPU (T4 refused);
  - write access to Drive (write, read back, remove a probe file);
  - Llama 3.1 access, by downloading its `config.json` with the user's token. This is a
    hard failure only if the queue gives Colab a Tulu job; otherwise it is a warning.
- **Rejected.**
  - The single overwritten lease file (D-055): two machines could both take a stale lease,
    and it kept no history.
  - A lock server, or Modal Dicts for Colab's claims: these add infrastructure that both
    platforms and a second user would need credentials for.
  - Marking done on exit 0 alone: a stage that exits 0 with a short shard list (a `--limit`
    left in a command, a skipped task) would be counted as finished.

### D-075 The Modal share: one container per checkpoint, metered against a $100 cap. ADOPTED
- **`modal_app.py`**:
  - **Image**: D-072's environment.
  - **Volumes**: `homog-models` (the HF cache, `HF_HOME`; every checkpoint and dataset is
    downloaded once, by the first job that needs it) and `homog-outputs` (the Drive layout).
  - **Secret**: `huggingface-secret`, which provides `HF_TOKEN`.
  - **GPU**: H100, with A100-80GB as the fallback; 4 CPU cores and 32 GiB per container.
  - **Each job** runs the Colab runner's own command (`job_command`): the unchanged
    `python -m homog.generate`, plus `--keep-cache`, with the Volume as its output root.
- **Launch**:
  - `modal deploy modal_app.py`, then `modal run modal_app.py::launch`. Spawned calls of a
    deployed app outlive the local process.
  - `launch` first runs the deployed app's environment probe and refuses to start unless the
    secret's `HF_TOKEN` can read `meta-llama/Llama-3.1-8B`: Tulu base is in the first wave,
    and a gated failure there would cost a container start and hand the job to Colab.
    `modal run modal_app.py::check` prints the same probe: the pins, whether the token is
    valid, and Llama access. On 2026-12-21 the secret's token was rejected by the Hub
    (OBSERVATIONS).
  - `modal run modal_app.py::plan` prints the admission decisions and spends nothing.
  - `modal app stop homog` stops everything; finished shards stay.
- **Metering** (`homog.modal_share.ledger`, files on the Volume under `modal/`). Each
  container call writes `modal/ledger/<job>/<stamp>.json` at its start and every minute:
  - GPU seconds, CPU core-seconds and GiB-seconds at the reservation (memory at the larger of
    the reservation and the cgroup peak), and their dollars;
  - the prices are the author's (H100 $0.001192/s, A100-80GB $0.000747/s, CPU
    $0.0000131/core/s, memory $0.00000222/GiB/s), UNVERIFIED against modal.com/pricing.
  - Metered dollars are an estimate. The billed figure is `modal billing report`, which
    shows full hours only. Container start-up before the job's clock, image builds, and the
    CPU functions (admission, inventory, pack) are not metered; a $3 reserve is held back for
    them.
- **Admission** (`homog.modal_share.admission`, run by a serialized CPU function).
  - **Projection**: each job is projected the way status.py projects Colab units
    (`budget.job_cost`), priced on Modal's GPUs. The H100 throughput is scaled from the
    measured or prior A100 by spec ratios until a Modal shard is measured.
  - **Allowance**: 1.5 x the job's high projection on the H100. The container stops itself
    past its allowance.
  - **The rule**: a job is admitted only if spent + committed + its allowance <= $100 - $3,
    where committed is what admitted jobs may still spend. The cap holds even if every job
    runs to its allowance.
  - **Order**: jobs are admitted in plan order. The first that does not fit waits, and so do
    the jobs after it, until running jobs finish and release what they did not spend. Each
    finished job runs the admission again. A job is rejected only if it does not fit with
    nothing else running.
  - **`tulu_deployed`** (`if_under_cap`) waits until every other Modal job has finished.
  - **Never back to Modal**: a rejected job goes to the Colab queue for good.
- **Handing a job to Colab** (`modal/rejected/<job>.json`, applied to the Drive queue by the
  sync as `queue/platform_moves.yaml`). This happens to a job that:
  - does not fit under the cap;
  - fails twice (a non-zero exit, or exit 0 with incomplete outputs);
  - exceeds its allowance;
  - nears the container's 20-hour timeout;
  - or is lost for an hour with no heartbeat.
  The Colab runner resumes it from its shards, after Colab's own jobs.
- **The 36-hour fallback**: status.py warns loudly if the share is unfinished 36 hours after
  `modal/launch.json`, or if Modal jobs failed or were lost. It prints `modal app stop homog`
  and `python -m homog.jobs move --all-modal --reason ...`, which hands every unfinished
  Modal job to Colab.
- **Sanity checks (D-066) cannot hold a Modal lineage**: Tulu's stages run in parallel, so a
  check (CPU, on the Drive side after the sync) flags a problem but cannot stop stages
  already running. The test job (Tulu SFT, 5 prompts per task) is verified and checked on
  CPU before the launch to catch a prompt-format bug first.
- **The test job** (`modal run modal_app.py::test`, configs/modal.yaml `test`) runs under its
  own id (`<root>/...`) and output root on the Volume. Its `--limit` shards never mix with the
  real layout, and its cost counts against the cap.
  - A rerun gets a new root, because the Volume is never overwritten: `modal_test` and
    `modal_test_2` ran while the secret's token was rejected; `modal_test_3` ran with the
    replaced token (2026-12-21).
  - The admission projects with the current root's throughput.
- **Fixed 2026-12-21: the waiting groups are decided after the first wave.** `decide()`
  judged whether the first wave was over before it decided that wave. So the last pass
  rejected the sweep (allowance $43.36 against $31.46 free) yet left Tulu deployed waiting,
  and no job was left to run the admission again. The share stalled from 11:17 to 11:50 UTC.
  - Now a first-wave job rejected in a pass counts as finished in that same pass. This is
    the rule the module docstring and `simulate()` already described; regression test in
    `tests/test_modal_share.py`.
  - `::launch` resumed the share on the author's launch OK: Tulu deployed is in that plan.
- **Observed 2026-12-21: allowances for checkpoints with no measured throughput.** The
  trajectory jobs were admitted at $2.37, priced from Tulu's test throughput. Olmo 3 Instruct
  is slower, so step_050 and step_300 stopped at their allowance with one NoveltyBench shard
  left each, and those shards went to Colab. The other trajectory jobs cost $2.06-2.21.
  - No change: the stop worked as designed and cost only two small Colab jobs.
- **Rejected.**
  - **A long-running coordinator function**: Modal caps a function at 24 hours, short of the
    36-hour window.
  - **Admitting everything up front at 1.5 x the high projection**: before anything was
    measured, this rejected a third of the share to Colab. The full prior projection is
    $25-99 on H100, or up to $137 on the A100-80GB fallback.
  - **Allowances priced on the dearer fallback GPU**: they would double the commitment for a
    GPU Modal may never assign. A job that lands on an A100-80GB and runs out of allowance
    hands the rest to Colab instead.
  - **A CPU prefetch stage for the checkpoints**: about a minute of GPU time per checkpoint
    (~$0.08 each) saves nothing that justifies another stage. Each checkpoint has one job
    per wave, so no two containers download the same one at once.

### D-076 Results in three copies: the Modal Volume (complete set), Drive (working copy), the laptop. ADOPTED
- **The three copies.**
  1. **Modal Volume `homog-outputs`**: the complete set. It holds Modal's shards, and
     Colab's are pushed up to it (`--drive-to-modal`), all in the Drive layout. The Modal
     ledger is under `modal/`, and the test jobs' outputs under `modal_test/`,
     `modal_test_2/` and `modal_test_3/`. No script ever deletes or overwrites a file there; only the author
     deletes it, by hand. The model cache `homog-models` is separate and may be cleared after
     the runs.
  2. **Google Drive**: the working copy for Colab and the analysis:
     `/content/drive/MyDrive/acl2027/generations` on Colab. A second user uses their
     shortcut to the shared folder (`DRIVE_ROOT` in the notebooks).
  3. **The laptop**: `./results/<run>/` (the run's folders in the output-root layout, so
     `HOMOG_OUTPUT_ROOT=results/<run>` works for analysis), and `./backups/<run>_<date>.zip`
     with `<zip>.sha256`.
- **Commands** (`scripts/`, thin over `homog.sync`):
  - `sync_results.py --modal-to-drive` copies Modal's shards into Drive. It then marks the
    Modal jobs complete on Drive as done, moves handed-over jobs to the Colab queue, and runs
    the pending-copy jobs whose Colab sources are done.
  - `sync_results.py --drive-to-modal` pushes Colab's shards up. The Colab notebook runs it
    at the start and the end of every session, and the CPU notebook after its jobs.
  - `pull_results.py --run R [--from drive|modal]` copies into `./results/R/`. The Volume is
    read with `modal volume get`.
  - `snapshot.py --run R` writes `./backups/R_<date>.zip` (with `SHA256SUMS` inside) and its
    `.sha256`; it never overwrites a backup.
  - `check_copies.py --modal --drive D --run R` compares the shard lists and sha256 of the
    Volume, Drive and the laptop.
  - All of them are resumable and skip what is already there. Each file is checked against
    the sha256 its manifest records before it is placed, and shard files are written before
    the manifest that lists them.
- **Never overwriting the Volume.**
  - Uploads use `modal volume put` without `--force`.
  - A unit that gains shards after it reached the Volume gets the merged manifest as
    `manifest.sync-<stamp>.json`. Readers of the Volume take the union of a unit's
    `manifest*.json` files, which must share one fingerprint.
  - Another file that changed (a re-run check report, Colab's growing `usage.jsonl`) goes up
    as `<stem>.v<sha8><suffix>`. Usage readers count a row once across these copies.
  - On the Volume only the Modal job producing a unit writes that unit, while it runs.
- **Not copied**: `embeddings/` (a cache rebuilt from the shards), `queue/` (Drive's own
  state) and temp files. Modal-owned files (`modal/`, `usage/modal/`) are never pushed up;
  on Drive they are replaced when they change.
- **Access to the Volume** is through the `modal` CLI in its own environment
  (`requirements-modal.txt`, `modal==1.4.2`; `$HOMOG_MODAL_BIN`). The SDK needs protobuf < 7,
  and `requirements.txt` pins 7.37.0. Listing and batched downloads are `modal run
  modal_app.py::inventory` / `::pack`; uploads are `modal volume put`.
- **Where the syncs run**: the sync needs Drive and Modal access in one place.
  - **On Colab**: the author's Modal token as Colab secrets.
  - **On the laptop**: Google Drive for desktop. It is not installed on this laptop
    (2026-12-21: no Drive app in /Applications, `~/Library/CloudStorage/` empty), so the
    Drive legs run on Colab until it is installed; `--drive-root` then takes the mirror path
    (`~/Library/CloudStorage/GoogleDrive-*/My Drive/acl2027/generations`).
- **`.gitignore`**: `results/`, `backups/`, any `GoogleDrive-*` or `CloudStorage` path, and the
  Modal CLI environment. Raw outputs never go into Git.
- **Rejected.**
  - rclone or the Drive API: another tool and another credential for each user.
  - The Modal SDK in `.venv`: it downgrades protobuf below the pin.
  - Overwriting manifests on the Volume: the author's rule.
  - Syncing the embedding cache: large, and rebuilt from the shards.

### D-077 A per-model grading rule tied to the trained output format: Olmo 3 RL-Zero Code is graded on its whole text by its last complete code block. ADOPTED (2026-12-23; resolves Q-014)
- **The rule** (`answer_rule: whole_text_last_answer`, set on a `models.yaml` stage or RL-checkpoint
  series; native format only):
  - It grades the whole generated text, even when the template opened a reasoning block the model
    never closed.
  - **Code**: the last closed fenced Python block that parses as a whole and defines the entry
    point. Helpers come from that block and the task prompt only. With no fences, it takes the last
    complete top-level function that defines the entry point.
  - It never takes an unclosed block, or a function still being written at the budget's cutoff.
  - A fence glued to the end of a line ("as expected.```python", "return x```") counts as a fence
    (`unglue_fences`). The model ends its reasoning that way in 18% of MBPP+ samples.
  - **Math**: the whole text, in D-042's order.
  - D-045 still holds: a truncated sample passes only with a complete answer before the cutoff.
- **Wiring**:
  - Verdicts record `answer_rule`.
  - The verify fingerprint adds the rule and its version (`last-complete-1`) only when one is
    set, so no other unit's fingerprint changes.
  - The metrics read each sample's text under its verdict's rule, and the verdict fingerprint is
    part of their own.
  - `python -m homog.verify --answer-rule model|format|whole_text_last_answer` (default `model`)
    regrades under either rule as a sensitivity.
- **Where it applies**: `olmo3_7b_rlzero/rlzero_code` and its RL-checkpoint series.
  - Like Think-SFT's after-`</think>` rule (D-070), it follows the format the checkpoint was
    trained to produce.
  - The Olmo 3 report (arXiv 2512.13961, Section 6.1) says RL-Zero trains with a "simple" custom
    prompt per domain, because simple templates beat `<think></think>` templates from the
    midtrained model.
  - The repo's template opens `<think>` (Q-014), and the model closes it in 49 of 8,576 samples.
- **The regrade** (2026-12-23, CPU, native, all prompts; pass@k with D-044 bootstrap CIs, in %;
  "extraction failures" counts no_code, syntax_error and missing_entry_point among samples that
  finished):

  | Model, rule | HumanEval+ pass@1 | pass@16 | extraction failures | MBPP+ pass@1 | pass@16 | extraction failures |
  |---|---|---|---|---|---|---|
  | Olmo 3 RL-Zero Code, D-064 | 0.3 [0.1, 0.5] | 4.3 [1.2, 7.5] | 801/804 (99.6%) | 0.1 [0.0, 0.2] | 1.9 [0.5, 3.5] | 2,427/2,430 (99.9%) |
  | Olmo 3 RL-Zero Code, (b) | 51.7 [46.3, 56.9] | 87.0 [81.4, 91.9] | 24/804 (3.0%) | 55.0 [51.2, 58.8] | 81.6 [77.5, 85.3] | 248/2,430 (10.2%) |
  | Olmo 3.1 RL-Zero Code, D-064 | 45.8 [40.0, 51.6] | 78.3 [72.0, 84.5] | 12/491 (2.4%) | 54.3 [50.4, 58.1] | 80.7 [76.7, 84.5] | 183/2,391 (7.7%) |
  | Olmo 3.1 RL-Zero Code, (b) | 45.1 [39.3, 50.9] | 77.6 [71.4, 83.9] | 0/491 (0.0%) | 53.3 [49.3, 57.2] | 80.7 [76.7, 84.8] | 145/2,391 (6.1%) |

- **Update 2026-12-23 (D-078)**: the pass@k values in this table count code found in reasoning
  that was cut off. Under D-078 the primary values for Olmo 3 RL-Zero Code are 29.7 and 35.6
  (pass@1) and 80.1 and 76.2 (pass@16). These values are now D-078's lenient sensitivity, and
  the decision below is unchanged.
- **The author's decision rule**:
  - The rule was: adopt (b) if D-064's extraction failures are high and its pass@1 is far below
    Ai2's numbers; keep D-064 if the two agree within about 2 points.
  - **Ai2 reports no HumanEval+ or MBPP+ score for any RL-Zero Code model.** Figure 24 of the
    report shows only train reward for code, and AIME for math. The HF card has no scores.
  - So the comparison is with the sibling, Olmo 3.1 RL-Zero Code, whose template opens no block:
    45.8 / 54.3 under D-064.
  - D-064 (99.6% / 99.9% extraction failures, pass@1 0.3 / 0.1) fails on both counts. (b) lands
    in the sibling's range. Adopted.
- **Olmo 3.1 RL-Zero Code keeps D-064.** (b) is within 1 point there (45.1 vs 45.8, 53.3 vs
  54.3). The gap is D-041 being laxer: it takes an unclosed final block in a finished sample, and
  helpers from any block.
  - So (b) may read Olmo 3 RL-Zero Code up to about 1 point low against models graded by D-041.
    This is a known asymmetry, to be reported with RQ4.
- **RL-Zero Math needs nothing.**
  - Neither Math template opens a block (`reasoning_open` is false in all 7,952 samples of each),
    so D-064 already reads the whole text, and (b) would grade identically.
  - Extraction failures: 1 of 4,777 finished samples (Olmo 3) and 0 of 4,722 (3.1).
  - pass@1 is 69.3 [65.9, 72.6] and 70.7 [67.3, 74.1].
  - A `\boxed{}` answer and an "Answer:" line appear together in 15 and 10 samples. In none
    does the line come after the box.
- **Rejected**:
  - **Keep D-064** (Q-014's option b): the cell would have no answers, and RQ4 would lose its
    Olmo 3 code control.
  - **Regenerate with a plain wrapper** (option c, about $6 of GPU): the exact code training
    prompt lives in open-instruct and is UNVERIFIED. The report says only that the evaluation
    prompts were "cleaned" to match the training prompts.
  - **One rule for the whole RL-Zero family, or for all of raw_chat**: the other three cells
    have no unclosed block, and switching them would move their scores by up to 1 point for no
    reason.
  - **D-041 on the whole text** (skipping only the answer region): it takes unclosed blocks and
    helpers from any block, which the author's rule forbids ("never take code from an incomplete
    draft").
- **Unblocked and open**:
  - The D-045 reruns at 4096 tokens for the RL-Zero Code cells (GPU; `scripts/status.py`).
  - Q-015: code written mid-reasoning in truncated samples.
  - Glued fences under D-041: 0.5-1.0% of Olmo 3.1 RL-Zero Code samples, 5 of 6,000 Tulu SFT
    MBPP+ native samples, and none in the other local code cells. The Olmo Instruct chain is not
    generated yet. D-041 is unchanged, so no existing grading moves.

### D-078 A truncated sample cut off inside its reasoning fails; the lenient grade is the appendix sensitivity. ADOPTED (the author's Q-015 decision, 2026-12-23)
- **The rule**, for every format with a reasoning section (raw_chat and reasoning_chat, i.e.
  Think-SFT, the Think chain and the RL-Zero models; the chat and base formats have none):
  - A truncated sample whose reasoning had not ended never reached its answer, so it fails as
    `truncated_no_answer`. This holds even if a complete code block, function or `\boxed{}`
    appears earlier in the reasoning. It is consistent with Q-001 (D-045) and with Think-SFT's
    after-`</think>` rule (D-070).
  - A truncated sample whose reasoning ended is graded on its final-answer part only, by the
    model's own rule (D-077 for Olmo 3 RL-Zero Code; D-041 and D-042 otherwise), under D-045.
  - Finished samples are unchanged.
- **Where the reasoning ends**:
  - At the last `</think>`, if the text has one.
  - Without one, a block its input opened (Think-SFT and the Think chain, `reasoning_open`)
    has not ended.
  - Otherwise the reasoning is undelimited: the RL-Zero output format, including Olmo 3
    RL-Zero Code, whose template opens a block it was not trained on (D-077).
    - **Code**: it ends where the first fenced Python block opens (fences glued to a line
      count). These models draft in prose and write the answer in a fence: 95.5% (HumanEval+)
      and 97.3% (MBPP+) of Olmo 3 RL-Zero Code's finished samples have exactly one fenced
      block, and 98.8% and 99.0% of Olmo 3.1's.
    - **Math**: the trained format puts the answer on the response's last line (Olmo 3 report,
      Figure 37: "The last line of your response should be the answer").
      - In finished samples, a median of 3 characters follows the last answer.
      - In truncated ones, a median of 916 (Olmo 3) and 953 (3.1) characters follows it: the
        model resumes ("Wait, let me double-check") or starts the solution again.
      - So the reasoning ends only with the response, and a truncated sample has not reached its
        answer.
- **The sensitivity** (the author's): each verdict of a sample cut off inside its reasoning also
  stores `lenient_status` and `lenient_outcome`. They grade the whole cut-off text by its last
  complete answer: for code D-077's `extract_last_complete` (the last closed, parseable block,
  else the last complete function; never an unclosed draft), for math D-042.
  - `scripts/summarize_verdicts.py --reasoning-cutoff` prints the affected samples per cell and
    pass@k both ways, with a paired bootstrap CI of the difference (lenient minus D-078), for
    the appendix.
- **Wiring**:
  - `homog.verify.truncation.reasoning_end`, and the verdict fields `cut_in_reasoning`,
    `lenient_status` and `lenient_outcome`.
  - Reasoning-format units add `reasoning_cutoff: reasoning-cutoff-1` to their verify
    fingerprint; chat and base units keep theirs.
  - The checks (D-066) count a cut sample as `in reasoning`, as before for Think-SFT. They
    now also grade with the model's D-077 rule (`homog.checks.cli.native_rule`); without it
    they read Olmo 3 RL-Zero Code's finished answers as empty.
  - Answer-level metrics read its text as empty, as already for Think-SFT (Q-016).
- **How many samples it affects** (real verdicts, 2026-12-23: the laptop copy of `core` and
  `rl_trajectory`, all prompts):
  - In the reasoning cells it changes the grade of 14.8-33.7% of samples, far above the 1%
    footnote threshold. So it goes in the main text, with the lenient table in the appendix.
  - "With an answer there" means the cut-off reasoning held a complete answer, which D-078
    now ignores.

  | Checkpoint | Task | Samples | Truncated | Cut in reasoning | With an answer there | Of those, pass | Share changed |
  |---|---|---|---|---|---|---|---|
  | Olmo-3-7B-RL-Zero-Code | HumanEval+ | 2,576 | 1,772 | 1,464 | 869 | 565 | 33.7% |
  | Olmo-3-7B-RL-Zero-Code | MBPP+ | 6,000 | 3,570 | 2,882 | 1,965 | 1,160 | 32.8% |
  | Olmo-3-7B-RL-Zero-Math | MATH-500 | 7,952 | 3,175 | 3,175 | 1,173 | 782 | 14.8% |
  | Olmo-3.1-7B-RL-Zero-Code | HumanEval+ | 2,576 | 2,085 | 1,960 | 823 | 608 | 31.9% |
  | Olmo-3.1-7B-RL-Zero-Code | MBPP+ | 6,000 | 3,609 | 3,266 | 1,606 | 945 | 26.8% |
  | Olmo-3.1-7B-RL-Zero-Math | MATH-500 | 7,952 | 3,230 | 3,230 | 1,264 | 941 | 15.9% |

  - **No reasoning section, so 0 affected**: Tulu SFT, DPO and final, and Llama 3.1 8B base,
    both decoders; and the Olmo 3 Instruct RL steps 050-400.
  - **Not in the laptop copy yet**: Think-SFT and the Think chain (Colab). Their after-`</think>`
    rule already fails these samples, so only their lenient grade is new.
- **The appendix table** (pass@k in %; paired bootstrap 95% CI of lenient minus D-078):

  | Checkpoint | Task | pass@1 D-078 | pass@1 lenient | Difference | pass@16 D-078 | pass@16 lenient | Difference |
  |---|---|---|---|---|---|---|---|
  | Olmo-3-7B-RL-Zero-Code | HumanEval+ | 29.7 | 51.6 | +21.9 [+19.1, +24.7] | 80.1 | 86.3 | +6.2 [+2.5, +9.9] |
  | Olmo-3-7B-RL-Zero-Code | MBPP+ | 35.6 | 55.0 | +19.4 [+17.4, +21.4] | 76.2 | 81.6 | +5.3 [+3.2, +7.8] |
  | Olmo-3-7B-RL-Zero-Math | MATH-500 | 59.5 | 69.3 | +9.8 [+8.6, +11.1] | 78.3 | 87.9 | +9.7 [+7.2, +12.3] |
  | Olmo-3.1-7B-RL-Zero-Code | HumanEval+ | 21.5 | 45.1 | +23.6 [+20.0, +27.3] | 46.0 | 77.6 | +31.7 [+24.8, +39.1] |
  | Olmo-3.1-7B-RL-Zero-Code | MBPP+ | 37.6 | 53.4 | +15.8 [+13.8, +17.8] | 65.5 | 80.7 | +15.2 [+11.8, +19.0] |
  | Olmo-3.1-7B-RL-Zero-Math | MATH-500 | 58.9 | 70.7 | +11.8 [+10.2, +13.5] | 75.3 | 87.1 | +11.9 [+9.1, +14.7] |

  - At 2048 code tokens and 4096 math tokens, the RL-Zero cells' pass@k is mostly a budget
    measurement (60-81% of code samples are truncated). RL-Zero trained with 16,384-token
    responses (Olmo 3 report, Table 49).
  - The D-045 reruns at 4096 tokens are the next step for these cells.
- **A known limit**: a fenced draft in the reasoning counts as the start of the answer.
  - Among truncated RL-Zero Code samples that reached a fence, those whose last block is followed
    by resumed-reasoning cues ("Wait", "let me check") are at most 0.9% of a cell's samples
    (regex estimate: 22 of 2,576 and 43 of 6,000 for Olmo 3; 4 and 4 for 3.1).
  - Under the 1% threshold: a footnote.
- **Rejected**:
  - **Keep D-045 as graded** (Q-015's option a): it credits answers the model had not committed
    to, and is inconsistent with Think-SFT's rule.
  - **Count only fenced code in truncated samples** (option b): a fenced block is not always the
    final answer for the delimited formats, and it does not cover math.
  - **Every truncated sample fails**: it would fail RL-Zero Code samples cut off while
    explaining a finished fenced answer.
  - **Detecting resumed reasoning with a phrase list**: fragile. It is used only for the
    estimate above.

### D-079 Samples with no answer are left out of the answer-level metrics, with their share reported. ADOPTED (the author's Q-016 decision, 2026-12-23)

- **Rule**: a sample whose graded answer is blank has no answer. That covers a reasoning
  sample cut off before its reasoning ended (D-070, D-078) and a finished sample that answered
  nothing. It is left out of every answer-level view, as code already left out samples without
  a program:
  - the semantic view of math and NoveltyBench (Vendi, cosine distance);
  - NoveltyBench's lexical and template metrics and its partition (`distinct_classes`).
- A response view with fewer than 2 answers has no diversity to measure, so its metrics are
  None for that prompt (`MIN_ANSWERS`). The paired design (D-046) then drops the prompt from
  that metric's comparison group, which `coverage` shows.
- The whole-output view keeps every sample: `token_entropy` and the appendix `full_*` metrics.
- **Reported**: each prompt's metric record carries `n_no_answer` and `answered_idx`; the
  partition labels align with `answered_idx`. `metrics_report` adds `no_answer_share` per cell
  (its share of samples with no answer), and `print_report` shows it as `no answer`.
- **Why**: blank strings are identical, so they read as homogeneity. That would make a cell
  look less diverse the more it truncates: 40-41% of the RL-Zero Math samples, and Think-SFT's
  truncated samples.
- **Wiring**: `homog.metrics.prompt_metrics` (`answered`, `MIN_ANSWERS`);
  `homog.analysis.diversity_summary`. `METRICS_VERSION` is now `metrics-3`, so units computed
  under `metrics-2` need `--recompute`. Only the pilot has metrics (on Drive); the Modal Volume
  has none.
- **Rejected**:
  - Keeping blank answers in, as identical texts: it measures truncation, not diversity.
  - Grading a cut-off sample's lenient text for metrics: D-078 says it never reached its answer.

### D-080 Exact entry-point names stay primary; a name-tolerant regrade is the sensitivity, reported once. ADOPTED (the author's Q-017 decision, 2026-12-23)

- **Primary**: unchanged. The function must have the entry point's exact name, as in EvalPlus'
  harness (D-041), so the numbers stay comparable to published MBPP+ results.
- **Sensitivity** (`homog.verify.stage.name_tolerant_unit`):
  - Samples it covers: those graded `missing_entry_point`, also when D-045 turned that into
    `truncated_no_answer` (the reason is kept in `error`).
  - Each is regraded if its graded text defines a function whose name equals the entry point up
    to case and underscores (`differ_at_one_bit_pos` for `differ_At_One_Bit_Pos`). That name is
    renamed to the entry point at every whole-word use (definition and recursive calls).
  - The same verifier and rules apply (D-045, D-077, D-078). A sample cut off in its reasoning
    has no answer to rename.
  - Another name is not a variant (`remove_first_last_char` for `remove_Occ`, `row_sum_sort` for
    `sort_matrix`), and stays a fail.
- **Output**: `verdicts/<run>_name_tolerant/`, mirroring the verdict units, with only the
  regraded samples. Each row is a full verdict row plus `name_variant` and `primary_outcome`.
  - The fingerprint is `name-tolerant-1` plus the primary unit's fingerprint hash. A shard is
    redone when its primary verdict shard changes.
  - The primary verdicts are never touched.
- **Runs**: `python -m homog.verify` runs it after the primary pass, on code units, so the
  queue's verify jobs produce it with no change to the queue. `--name-tolerant` runs only it, on
  verdicts already built; `--skip-name-tolerant` leaves it out. A job's completion does not
  need it. `sync_results.py` copies the folder (`run_prefixes`).
- **Report**: `scripts/summarize_verdicts.py --name-tolerant <output_root>/verdicts/<run>_name_tolerant`
  prints the counts and pass@k both ways, with the paired difference
  (`homog.analysis.name_tolerance`, `homog.analysis.sensitivity`).
- **Results (2026-12-23, laptop, CPU)**: MBPP+ only; HumanEval+ has no variants.

  | Checkpoint | Decoder | Missing entry point | Variants | Pass once renamed | pass@1 exact -> tolerant, difference [95% paired CI] |
  |---|---|---|---|---|---|
  | Llama 3.1 8B base | native | 294 | 68 | 18 | 32.5 -> 32.8, +0.3 [+0.2, +0.5] |
  | Tulu 3 SFT | native | 847 | 264 | 104 | 45.6 -> 47.3, +1.7 [+1.1, +2.5] |
  | Tulu 3 SFT | deployed | 572 | 215 | 87 | 53.9 -> 55.4, +1.5 [+0.8, +2.2] |
  | Tulu 3 DPO | native | 1,446 | 569 | 249 | 46.9 -> 51.1, +4.2 [+2.6, +5.9] |
  | Tulu 3 DPO | deployed | 1,408 | 590 | 277 | 48.1 -> 52.8, +4.6 [+2.8, +6.6] |
  | Tulu 3 final | native | 1,420 | 624 | 280 | 47.5 -> 52.2, +4.7 [+3.0, +6.5] |
  | Tulu 3 final | deployed | 1,380 | 634 | 292 | 48.8 -> 53.7, +4.9 [+3.0, +6.9] |
  | Olmo 3 RL-Zero Code | native | 263 | 75 | 60 | 35.6 -> 36.6, +1.0 [+0.5, +1.6] |
  | Olmo 3.1 RL-Zero Code | native | 140 | 52 | 45 | 37.6 -> 38.4, +0.8 [+0.4, +1.2] |
  | Olmo 3 Instruct RL steps 050-400 | native | 331-429 | 130-146 | 58-74 | +2.4 to +3.1 (150 prompts) |

  - Samples: 6,000 per Tulu and RL-Zero cell (375 prompts x 16), 2,400 per RL step (150 x 16).
    pass@k uses 374 prompts for MBPP+ (one reference fails on macOS, D-044).
  - pass@16 moves by 0 to +5.6 points (Tulu final deployed the most).
  - **For RQ1**: Tulu's SFT -> DPO change in native MBPP+ pass@1 is +1.3 points with exact
    names and +3.8 name-tolerant (point estimates; the transition's own CI is not computed
    here). The exact-name grade understates the DPO step's gain but does not flip its sign.
  - **For RQ3**: the variant share is flat across the RL steps (5.4-6.1% of samples), so it
    does not drive the trajectory.
- **Rejected**:
  - (b) as the primary grade: it departs from EvalPlus and from published MBPP+ numbers.
  - A broader rule, such as taking the only function a response defines, or a descriptive
    rename: responses also define helpers and `test_<entry point>` functions, so the answer
    would be a guess. The assert in the prompt names the function, so using that name is part
    of the task.
  - Rewriting the primary verdicts in place: one record would hold two grades, and the
    fingerprints of finished units would change.

## C. Open questions that need the author (2026-11-28)

- **Q-001 Truncation at 4096 tokens.** Olmo 3 Instruct ships `max_new_tokens` 32768 and the
  RL-Zero models were trained for long reasoning; some MATH-500 samples will hit the cap.
  Proposal: store `finish_reason`, report the truncation rate per model x task, and treat
  truncated samples as incorrect in pass@k but exclude them from strategy clustering.
  Update 2026-12-01: verdicts carry `truncated`, and truncated code that still parses is
  executed like any other (D-041), so either policy can be applied in analysis. pass@k
  (D-044) does not yet apply the proposal; it needs the author's decision.
  **RESOLVED 2026-12-01 by the author: D-045.** Still open: whether truncated samples enter
  RQ2's strategy clustering (the proposal above excluded them).
  **RESOLVED 2026-12-18 by the author: keep them in (D-050).** The strategy metrics count
  passing truncated samples like any other correct solution, since under D-045 they hold a
  complete answer. `strategy.include_truncated: false` remains available for a sensitivity
  check only.
- **Q-002 Prompt format for base models.** `Olmo-3-1025-7B` and `Llama-3.1-8B` have no chat
  template (verified: Ai2 removed `chat_template.jinja` from the Olmo base on 2025-12-03).
  The base -> SFT transition therefore changes both weights and prompt format. Options: a fixed
  plain-text completion template for base models, plus an ablation that runs SFT with the same
  plain template to size the format effect.
  Update 2026-11-30: implemented as proposed (`prompt_format: plain` on base stages,
  templates in `configs/prompts.yaml`, D-032). An experiment can override a stage's format
  (`prompt_format:` on a model entry) for the ablation. The ablation itself is not yet
  scheduled.
  Update 2026-12-01: the plain template is now a fixed 3-shot format (`base_fewshot`), and the
  ablation is a flag, `base_format_control: true`, that runs a chat checkpoint in both formats
  (D-036). Still not scheduled in Q-009's run order.
- **Q-003 Token entropy with vLLM.** vLLM returns top-k logprobs, not the full distribution, so
  exact per-token entropy needs logits. Options: (a) entropy truncated to the top-20 logprobs
  (cheap, biased low, consistent across models); (b) exact entropy from a transformers
  re-scoring pass on a subset. Decide in the generation task.
  Resolved 2026-11-30: option (a), see D-034.
- **Q-004 NoveltyBench scoring.** v1.0 partitions with a DeBERTa-v3-large classifier and scores
  utility with Skywork-Reward-Gemma-2-27B. A 27B model in bf16 needs about 54 GB, which fits
  neither the L4 nor the A100 40 GB without quantization. v1.1 uses paid API judges. Options:
  v1.0 partitioning (open, cheap) plus a smaller open reward model for utility (deviation to
  report); or v1.1 judges on a subset (cost, external service).
- **Q-005 k = 16 vs the pass@k crossover.** Yue et al. (2025) report base models overtaking RL
  models at large k. With k = 16 we can only see a crossover that happens at k <= 16. Option:
  k = 64 on a subset of MATH-500 and MBPP+ for the final RLVR and its DPO parent only.
  Update 2026-12-20: closed by D-059 (adopted): k = 64 is dropped, which would cost 15-30
  units. The test runs at k <= 16 on all 497 + 375 prompts instead. On the pilot's 40 prompts, MATH-500
  pass@16 is -0.05 [-0.125, 0.000] for final vs SFT, so the full set's ~3.5x tighter CI could
  show a crossover at k = 16 if one exists.
- **Q-006 Budget estimate (rough, UNVERIFIED until measured).** RQ1 + RQ3 + RQ4 need about
  18 models (8 lineage stages, 8 extra RL checkpoints, 2 RL-Zero). With 1,142 prompts (164 + 378
  + 500 + 100 curated NoveltyBench), k = 16 and 2 decoders, that is ~658k samples. At an assumed
  ~350 output tokens each, ~230M output tokens; at an assumed 1,000 tok/s aggregate, ~64
  GPU-hours before RQ5. The real throughput must come from the first Colab run.
  Update 2026-11-28 (D-031): Think-SFT adds a 19th model, and the RQ5 grid and RQ2's k = 64
  subset come on top. Re-estimate after the throughput run (Q-009).
  Update 2026-12-20: replaced by the pilot's measured projection (OBSERVATIONS 2026-12-20).
  The plan is D-059.
- **Q-007 Olmo 3 7B is KV-cache-bound on an L4.** Its config has 32 KV heads (full MHA):
  512 KiB of bf16 KV cache per token, vs 128 KiB for Llama 3.1 8B (8 KV heads). After 14.6 GB of
  weights, an L4 holds roughly 11k cached tokens, i.e. low concurrency. Prefer A100 sessions
  for Olmo runs. An fp8 KV cache would also change numerics, so treat it as forbidden under
  D-012 unless the author decides otherwise.
  Update 2026-12-20: the pilot is consistent with this even on the A100. Throughput drops
  from ~2,950 to 1,650 tokens/s on the final model's long MATH-500 outputs. The L4 is still
  unmeasured. D-059 keeps every Olmo job on an A100.
- **Q-008 Sampling Think-SFT within 4096 tokens (added 2026-11-28, D-029).**
  - Facts, checked on the Hub at 6ff857587e04: the chat template's generation prompt ends with
    `<|im_start|>assistant\n<think>`, so every sample opens a reasoning trace.
    `generation_config.json` sets T 0.6 / top_p 0.95 / max_new_tokens 32768.
  - Karouzos et al. generate with a 32,768-token length. They also run the Think checkpoints
    with an empty `<think>\n</think>\n` block prefilled ("Think-not-thinking") *(full text,
    Sec. 3)*.
  - Proposal: sample Think-SFT with the think block closed at once, so it answers directly. This
    makes it comparable to Instruct-SFT, whose SFT data has reasoning traces stripped. Store the
    exact prefill string in every record, and report the truncation rate as for every model
    (Q-001).
  - Rejected:
    - Letting it think within 4096 tokens: many traces would likely be cut before the answer
      (UNVERIFIED until measured).
    - Raising `max_model_len` for this one model: it breaks a hard constraint, and Olmo is
      already KV-bound (Q-007).
  - Caveat: as with Q-002, the base -> Think-SFT transition then changes both the weights and
    the output format.
  - Update 2026-11-30: implemented as `assistant_prefill: "\n</think>\n"` in `models.yaml`.
    The rendered input ends in `<think>\n</think>\n`, checked with `scripts/preview_inputs.py`.
    New caveat: the default system prompts differ. Think-SFT's template injects "You are Olmo, a
    helpful AI assistant built by Ai2..." while Instruct-SFT/DPO/final inject "You are a
    helpful function-calling AI assistant...". The Think-SFT -> Instruct-SFT transition
    therefore also changes the system prompt. Options: keep each checkpoint's own default (as
    now), or pass one fixed system prompt to all chat checkpoints.
  - Update 2026-12-20 (D-062, D-064): the warm start (think block closed) is in the optional
    `think.yaml`, last in the queue, so RQ1's base -> Think-SFT -> Instruct-SFT transition runs
    only if budget remains. The Think chain (Think-SFT -> Think-DPO -> Think) also runs there,
    reasoning in its own template within 4096 tokens (raw_chat). Expect much truncation; the
    sanity checks and status.py report the rate. The 4096 limit itself is unchanged.
  - **Resolved 2026-12-20 by the author (D-069, D-070).** Think-SFT is a stage of RQ1's main
    chain, in `main.yaml`, and it reasons. It runs in reasoning_chat with 4096 new tokens on
    MATH-500 and 2048 elsewhere, max_model_len 5120, on an A100. It is graded after
    `</think>`. The closed-think prefill is removed. The system-prompt caveat above still
    holds for Think-SFT -> Instruct-SFT.
- **Q-009 Run order under the budget (PROPOSED, 2026-11-28, D-031).**
  - Measure first: a CPU smoke run, then one Colab run of Olmo-3-7B-Instruct on a prompt subset
    to replace Q-006's assumed throughput.
  - Then run one job per model, covering all of that model's decoder configs, in this order:
    1. The Olmo Instruct chain: base, Think-SFT, SFT, DPO, final (native + deployed). These are
       RQ1, the ends of RQ3 (DPO = step 0, final = step 450) and the RQ5 anchors.
    2. The eight `step_` checkpoints (native + deployed) for RQ3.
    3. The RQ5 temperature x min-p grid on a fixed prompt subset at each Olmo stage.
    4. The Tulu chain (native + deployed) for the RQ1 replication.
    5. k = 64 on a MATH-500 and MBPP+ subset for the final model vs its DPO parent only, for RQ2
       (Q-005).
    6. RL-Zero Code/Math finals, then their step series if budget remains.
  - Why: every completed step is usable in the paper even if later steps never run, and the
    contributions come before the replication.
  - Update 2026-12-18 (D-057): step "measure first" is now the pilot
    (`configs/experiments/pilot.yaml`, Instruct-SFT vs Instruct, 40 prompts per task). Step 1
    plus step 4 are `configs/experiments/main.yaml`. `scripts/pilot_report.py` projects its
    units; what to cut, if anything, is decided once the pilot report is in.
  - Update 2026-12-20 (D-059, ADOPTED; configs in D-060): the pilot report is in. `main.yaml` projects at
    66-161 A100 units, so D-059 replaces it with four staged configs. Their order is core
    Olmo, RQ3, RQ5, then the replication cells, which follows this list's principle. D-059
    also gives the cut order. RQ3's 8 steps with both decoders on all prompts would cost
    112-152 units alone, so D-059 runs 4 steps, native, on 100 prompts.
  - Update 2026-12-20 (D-062, ADOPTED): the author chose the full experiment set with the
    contributions first. `configs/queue.yaml` orders it: Olmo core native, RL trajectory,
    decoding sweep, Tulu core native, RL-Zero, the deployed decoder, then Think (optional).
    The whole set projects at 101-283 A100 units, so the end of the plan is cut as needed.
- **Q-010 Tulu 3 and the BOS token (added 2026-11-30).** Tulu 3's chat template has no
  `bos_token`, so its chat inputs start without `<|begin_of_text|>`. Our tokenization matches
  transformers' own `apply_chat_template(tokenize=True)` exactly, but whether Tulu was *trained*
  with a BOS token is UNVERIFIED; its model card does not mention BOS. The Llama-3.1-8B base,
  in plain format, does get BOS from its tokenizer. Check open-instruct's training
  tokenization before the Tulu runs.
- **Q-011 RL-Zero prompting (added 2026-11-30). RESOLVED 2026-12-20 by D-064 (option a).** Neither RL-Zero
  model can take our shared chat formats as they are. Seen with `scripts/preview_inputs.py`:
  - `Olmo-3-7B-RL-Zero-Math`'s "chat template" is a plain math wrapper, with no chat markers.
    It wraps any user text in "Solve the following math problem step by step... Answer:
    $Answer...", even code and NoveltyBench prompts. Our boxed-answer instruction then
    conflicts with its "Answer:" format.
  - `Olmo-3-7B-RL-Zero-Code` opens a `<think>` block, so our code response prefix lands inside
    the reasoning trace.
  - Options:
    - (a) Run each RL-Zero model only on its own domain, with task text passed raw (no extra
      instruction), and close or keep the think block as decided for Think-SFT (Q-008).
    - (b) Drop RL-Zero from the generation runs, if RQ4 becomes a citation of Karouzos et
      al. (D-031 proposal).
  - Needs a per-model prompt override, which the pipeline does not have yet.
- **Q-012 The output budget differs by prompt format (added 2026-12-01, D-036).** With
  max_model_len 4096 and `max_new_tokens: null`, a sample may use 4096 minus its input length.
  The three MATH-500 exemplars cost about 870 tokens, so base_fewshot runs get at least 2,415
  output tokens on MATH-500, against at least 3,289 for Olmo 3 Instruct in chat (longest
  prompts, measured 2026-12-01). If answers are long, truncation then depends on the format,
  not only on the model (Q-001).
  - Options: (a) one `max_new_tokens` for every format, small enough for the longest few-shot
    input (<= 2,400); (b) keep the format-dependent budget and report truncation per format;
    (c) shorter MATH-500 exemplars.
  - Proposal: decide after the throughput run. If Olmo 3 Instruct's MATH-500 outputs rarely
    exceed 2,400 tokens, take (a) with `max_new_tokens: 2400`; otherwise (b).
  - Update 2026-12-01: under D-045, truncation is reported per format (each format is its
    own cell), and cells above 5% get a rerun at 4096 new tokens whatever the main budget.
  - Update 2026-12-20 (pilot): 18.8% of Olmo 3 Instruct's MATH-500 samples hit the pilot's
    2,048-token cap, so its outputs do not rarely exceed 2,400 tokens, and (a) is out. Main
    keeps `max_new_tokens: null` with truncation reported per format, which is (b).
    Adopted with D-059 (the author, 2026-12-20). Every staged config keeps null.

- **Q-013 The strategy annotation study (added 2026-12-18, D-053).** The clustering
  thresholds (code 0.08, math 0.16) are calibrated only on hand-written sets, and the math one
  is weak (kappa 0.29, D-050). The kit is ready; it needs:
  - two annotators who know Python and competition math (the author and one other?);
  - an estimated 2-3 hours each for 150 code pairs, and as long again for a math set;
  - samples first: the pairs come from the real Olmo 3 and Tulu 3 runs, so this follows the
    first full code and math generations.
  - Proposal: run the code set (150 pairs) and a math set (100 pairs). Keep each threshold if
    its kappa with the majority is at least 0.6. Otherwise report only the AST hash for code
    and drop or rework the math strategy metric.
- **Q-014 Olmo 3 RL-Zero Code never closes the reasoning block its template opens (added
  2026-12-21, D-064).**
  - **The template**: Olmo-3-7B-RL-Zero-Code@a961af69d75f renders the generic Olmo 3 chat
    template (the "function-calling assistant" system prompt), ending in
    `<|im_start|>assistant\n<think>`.
  - **The siblings use a plain wrapper**: Olmo-3-7B-RL-Zero-Math and Olmo-3.1-7B-RL-Zero-Code
    use "Solve the following ... step by step", with no reasoning block.
  - **What the model does**: it reasons, then writes a polished answer with a code block, but
    writes `</think>` in only 49 of 8,576 samples. `</think>` is a normal, non-special token
    (id 100269) that decoding keeps, so this is the model's behaviour.
  - **Under D-064's rule there is no answer.** In the first 10 prompts of each task, pass@1 is
    0.006 (HumanEval+) and 0.000 (MBPP+). Olmo 3.1 RL-Zero Code scores 0.69 and 0.48 on the same
    prompts, and both RL-Zero Math models score 0.61-0.64.
  - **The answers are there**: 801 of the 804 HumanEval+ samples that stopped on their own,
    and 2,426 of the 2,430 for MBPP+, contain a complete code block. In all, 39% (HumanEval+)
    and 48% (MBPP+) have one; most of the rest hit the 2048-token cap.
  - **Options**:
    - (a) When the template opened a reasoning block the model never closed, grade the whole
      text, as for the sibling cells whose templates open none. Answer-level diversity metrics
      would read the same text (D-070). CPU only: verify and metrics `--recompute`.
    - (b) Keep D-064 as it is. Report the checkpoint as not closing its own template's block,
      and use Olmo 3.1 RL-Zero Code as RQ4's code control.
    - (c) Regenerate with the siblings' plain wrapper, about $6 of GPU. Whether RL-Zero
      training used that wrapper is UNVERIFIED.
  - **Proposal**: (a), applied to this cell only and reported as a deviation from the
    checkpoint's template. The D-045 reruns (4096 tokens) for the four RL-Zero Code cells,
    60-81% truncated, wait for this decision; under (b) they cannot help this cell.
  - **RESOLVED 2026-12-23 by the author's decision rule: D-077.** The author asked for a CPU
    regrade under D-064 and under a whole-text rule that takes the last complete, syntactically
    valid code block. D-064's extraction failures were 99.6% (HumanEval+) and 99.9% (MBPP+), and
    Ai2 reports no code scores for this model. The whole-text rule is adopted for this checkpoint
    only.
- **Q-015 Code written mid-reasoning in truncated samples (added 2026-12-23, D-045, D-077).**
  - **What happens**: under D-045, a truncated sample passes if a complete answer came before
    the cutoff. In RL-Zero Code cells, most such passes are a function written in the reasoning
    with no fences ("the code structure will look something like this: def ..."), followed by
    more reasoning, then the cutoff.
    - Truncated passes are 700 of 2,576 samples (Olmo 3, (b), HumanEval+), 569 of them bare
      functions.
    - They are 709 of 2,576 for Olmo 3.1 under D-064, 625 of them bare.
  - **How much it moves pass@1** (%):

    | Cell | As graded | No bare code in truncated samples | Truncated always fails |
    |---|---|---|---|
    | Olmo 3 RL-Zero Code (b), HumanEval+ | 51.7 | 29.6 | 24.5 |
    | Olmo 3 RL-Zero Code (b), MBPP+ | 55.0 | 35.5 | 30.9 |
    | Olmo 3.1 RL-Zero Code (D-064), HumanEval+ | 45.8 | 21.5 | 18.3 |
    | Olmo 3.1 RL-Zero Code (D-064), MBPP+ | 54.3 | 37.6 | 33.9 |

  - **Scope**: this is D-045 itself, not D-077. It applies to every model graded at 2048 tokens,
    most where truncation is high (60-69% for these cells). Math treats it the same way: a
    `\boxed{}` inside the reasoning counts.
  - **Options**:
    - (a) Keep D-045, which matches how math is graded.
    - (b) In truncated samples, count only fenced code.
    - (c) Keep (a) for the main numbers and report "truncated always fails" as a sensitivity.
  - **Proposal**: (c). The D-045 reruns at 4096 tokens will also shrink the effect. Needs the
    author.
  - **RESOLVED 2026-12-23 by the author: neither option; D-078.** A truncated sample cut off
    inside its reasoning fails, and code counts only in the final-answer part. The lenient
    version (the last complete code block in the cut-off reasoning) is the appendix
    sensitivity. The rule applies to every model with a reasoning section.
- **Q-016 Answer-level metrics for samples with no answer (added 2026-12-23, D-070, D-078).**
  - Answer-level metrics read a cut-off reasoning sample's text as empty. For code this changes
    nothing, since the semantic view uses programs and skips samples without one.
  - For math (and Think-SFT's NoveltyBench), empty strings enter the semantic and lexical views,
    and identical empty texts look homogeneous. Under D-078 this covers the truncated share of
    the RL-Zero Math cells (40-41%). Before D-078 it covered Think-SFT's truncated samples only.
  - **Proposal**: leave samples with no answer out of the answer-level views, as code does, and
    report their share next to each metric. Needs the author; nothing computes metrics yet.
  - **RESOLVED 2026-12-23 by the author: adopt the proposal; D-079.**
- **Q-017 Tulu renames MBPP+ functions to snake_case (added 2026-12-23, D-041).**
  - In the first real verdicts, `missing_entry_point` is 14% (SFT), 24% (DPO) and 24% (final)
    of Tulu's native MBPP+ samples. The model writes `differ_at_one_bit_pos` where the task's
    assert says `differ_At_One_Bit_Pos`.
  - EvalPlus calls the exact name, so these fail, and D-041 follows it. Olmo 3 RL-Zero Code does
    the same in 60 samples (D-077).
  - **Options**:
    - (a) Keep exact names (EvalPlus' convention; comparable to published MBPP+ numbers).
    - (b) Also accept a function whose name matches up to case and underscores, as a
      sensitivity.
  - **Proposal**: (a) for the main numbers, with (b) reported once, because the DPO step looks
    like it raises the renaming rate (SFT 847 against DPO 1,446 of 6,000), which RQ1 would
    otherwise read as a quality loss. Needs the author.
  - **RESOLVED 2026-12-23 by the author: adopt the proposal; D-080.** Correction: the counts
    above are all of `missing_entry_point`. Only 264 (SFT), 569 (DPO) and 624 (final) of them
    are case or underscore variants; the rest use another name (`remove_first_last_char` for
    `remove_Occ`), which stays a fail under both grades.

---

## D. Hub snapshot: `scripts/verify_hub.py` output (2026-11-28)

Command: `python scripts/verify_hub.py --out-md outputs/hub/verify_hub.md --out-json outputs/hub/verify_hub.json` (exit code 0). Re-run after D-031 added the Think-SFT stage; it replaces the 09:43 UTC snapshot.

Generated 2026-11-28 11:40 UTC by `scripts/verify_hub.py` (huggingface_hub 2.5.0; HF token present: yes). Weights GB = sum of weight files on that revision, in 1e9 bytes. Params from the Hub's safetensors metadata.

**Stage checkpoints**

| repo | used as | status | sha | params | weights GB | access | license | chat template | last modified |
|---|---|---|---|---|---|---|---|---|---|
| `allenai/Olmo-3-1025-7B`@a81bae42db3975be1671e27b9c9a56da1a9f980f | olmo3_7b_instruct/base, olmo3_7b_rlzero/base | ok | `a81bae42db39` | 7.30B | 14.60 | open | apache-2.0 | no | 2026-04-21 |
| `allenai/Olmo-3-7B-Think-SFT`@6ff857587e040d6d523a3d5f3a56e918f5401d66 | olmo3_7b_instruct/sft_think_warmstart, olmo3_7b_think/sft | ok | `6ff857587e04` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-01-05 |
| `allenai/Olmo-3-7B-Instruct-SFT`@e1452fc572d51966ff4aaeb25118b891eb93e549 | olmo3_7b_instruct/sft | ok | `e1452fc572d5` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-01-05 |
| `allenai/Olmo-3-7B-Instruct-DPO`@b33130b7de49f0c2553b5c2b3bc8409ff3e627d1 | olmo3_7b_instruct/dpo | ok | `b33130b7de49` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-06-25 |
| `allenai/Olmo-3-7B-Instruct`@6e5971d9eba42665f5bd5a0fcf047f299ce1dccc | olmo3_7b_instruct/rlvr | ok | `6e5971d9eba4` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-06-25 |
| `allenai/Olmo-3-7B-RL-Zero-Code`@a961af69d75f9c52b3ae4db7b1664d890229b7ca | olmo3_7b_rlzero/rlzero_code | ok | `a961af69d75f` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-06-25 |
| `allenai/Olmo-3-7B-RL-Zero-Math`@dee26a4074b88215cd1326472e1ab14d0259d892 | olmo3_7b_rlzero/rlzero_math | ok | `dee26a4074b8` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-06-25 |
| `allenai/Olmo-3.1-7B-RL-Zero-Code`@1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90 | olmo31_7b_rlzero/rlzero_code | ok | `1ca3bb30f0e5` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-06-25 |
| `allenai/Olmo-3.1-7B-RL-Zero-Math`@364820b002fc8e81d11a81c7fc9dd6b49c83cd05 | olmo31_7b_rlzero/rlzero_math | ok | `364820b002fc` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-06-25 |
| `allenai/Olmo-3-7B-RL-Zero-Mix`@73b2b1a50d94aec859e22c9b4a524416b5a3a739 | olmo3_7b_rlzero_mix/rlzero_mix | ok | `73b2b1a50d94` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-06-25 |
| `meta-llama/Llama-3.1-8B`@d04e592bb4f6aa9cfee91e2e20afa771667e1d4b | tulu3_8b/base | ok | `d04e592bb4f6` | 8.03B | 16.06 | gated (manual), access ok | llama3.1 | no | 2024-10-16 |
| `allenai/Llama-3.1-Tulu-3-8B-SFT`@f2a0b46b0cfda21003c6141b1ff837b7e165524d | tulu3_8b/sft | ok | `f2a0b46b0cfd` | 8.03B | 16.06 | open | llama3.1 | yes | 2025-01-30 |
| `allenai/Llama-3.1-Tulu-3-8B-DPO`@a7beb67e33ffd01cc87ac3b46cadc1000985b8db | tulu3_8b/dpo | ok | `a7beb67e33ff` | 8.03B | 16.06 | open | llama3.1 | yes | 2025-06-11 |
| `allenai/Llama-3.1-Tulu-3-8B`@666943798adbde0b1aff34626007e26986a3c107 | tulu3_8b/rlvr | ok | `666943798adb` | 8.03B | 16.06 | open | llama3.1 | yes | 2025-02-13 |
| `allenai/Olmo-3-7B-Think-DPO`@7b18bf927b430ff06376fdfa5610eb3b1b6a5c38 | olmo3_7b_think/dpo | ok | `7b18bf927b43` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-06-25 |
| `allenai/Olmo-3-7B-Think`@d97e442d7cc678210054dbcc9b440894d62c89a4 | olmo3_7b_think/rlvr | ok | `d97e442d7cc6` | 7.30B | 14.60 | open | apache-2.0 | yes | 2026-06-25 |
| `Qwen/Qwen2.5-0.5B-Instruct`@7ae557604adf67be50417f59c2c2f167def9a775 | cpu_smoke/smoke | ok | `7ae557604adf` | 0.49B | 0.99 | open | apache-2.0 | yes | 2024-09-25 |

**Intermediate RL checkpoints (queried)**

Checkpoints for `allenai/Olmo-3-7B-Instruct` (olmo3_7b_instruct), branch pattern `^step_?\d+$`.
All branches on the repo: `main`, `step_050`, `step_100`, `step_150`, `step_200`, `step_250`, `step_300`, `step_350`, `step_400`.
Matching checkpoint branches: 8.
`main` weights equal a step branch: **no** (none of them).

| branch | status | sha | params | weights GB | weights fingerprint | last modified |
|---|---|---|---|---|---|---|
| `step_050` | ok | `79da5cf97ea7` | 7.30B | 14.60 | `86825f448766051e` | 2025-11-20 |
| `step_100` | ok | `b705ea628af0` | 7.30B | 14.60 | `9c14a377bec0d733` | 2025-11-20 |
| `step_150` | ok | `0b285ee1d502` | 7.30B | 14.60 | `afd286f5dffbb2f8` | 2025-11-20 |
| `step_200` | ok | `71e18f5221e2` | 7.30B | 14.60 | `79984c35e6999bcd` | 2025-11-20 |
| `step_250` | ok | `b143ad4cc631` | 7.30B | 14.60 | `099f3b790dea4982` | 2025-11-20 |
| `step_300` | ok | `aa8dffc0678e` | 7.30B | 14.60 | `9bd2cf9db3f80535` | 2025-11-20 |
| `step_350` | ok | `94b6fb299685` | 7.30B | 14.60 | `ceae5e5b0499a07b` | 2025-11-20 |
| `step_400` | ok | `2c2cf7cefa23` | 7.30B | 14.60 | `f9f17db03ddb6189` | 2025-11-20 |
| `main` | - | - | - | - | `1e99fa727aa667eb` | - |

**Other RL checkpoint series (listed only)**

- `allenai/Olmo-3-7B-RL-Zero-Code` (olmo3_7b_rlzero): 29 checkpoint branches, `step_100` .. `step_2900`; other branches: `main`.
  Steps: step_100, step_200, step_300, step_400, step_500, step_600, step_700, step_800, step_900, step_1000, step_1100, step_1200, step_1300, step_1400, step_1500, step_1600, step_1700, step_1800, step_1900, step_2000, step_2100, step_2200, step_2300, step_2400, step_2500, step_2600, step_2700, step_2800, step_2900
- `allenai/Olmo-3-7B-RL-Zero-Math` (olmo3_7b_rlzero): 19 checkpoint branches, `step_100` .. `step_1900`; other branches: `main`.
  Steps: step_100, step_200, step_300, step_400, step_500, step_600, step_700, step_800, step_900, step_1000, step_1100, step_1200, step_1300, step_1400, step_1500, step_1600, step_1700, step_1800, step_1900
- `allenai/Olmo-3.1-7B-RL-Zero-Code` (olmo31_7b_rlzero): 33 checkpoint branches, `step_050` .. `step_1950`; other branches: `main`.
  Steps: step_050, step_100, step_150, step_200, step_250, step_300, step_350, step_400, step_450, step_500, step_550, step_600, step_650, step_700, step_0800, step_0850, step_0900, step_1000, step_1050, step_1100, step_1150, step_1200, step_1250, step_1300, step_1350, step_1400, step_1450, step_1500, step_1600, step_1700, step_1750, step_1900, step_1950
- `allenai/Olmo-3.1-7B-RL-Zero-Math` (olmo31_7b_rlzero): 28 checkpoint branches, `step_0100` .. `step_2800`; other branches: `main`.
  Steps: step_0100, step_0200, step_0300, step_0400, step_0500, step_0600, step_0700, step_0800, step_0900, step_1000, step_1100, step_1200, step_1300, step_1400, step_1500, step_1600, step_1700, step_1800, step_1900, step_2000, step_2100, step_2200, step_2300, step_2400, step_2500, step_2600, step_2700, step_2800

**Datasets**

| dataset | task | status | sha | files | size GB | access | license | last modified |
|---|---|---|---|---|---|---|---|---|
| `evalplus/humanevalplus` | humanevalplus (code) | ok | `d32357cf319e` | 4 | 0.01 | open | apache-2.0 | 2024-05-01 |
| `evalplus/mbppplus` | mbppplus (code) | ok | `b2d74c91837c` | 3 | 0.00 | open | apache-2.0 | 2024-04-17 |
| `HuggingFaceH4/MATH-500` | math500 (math) | ok | `6e4ed1a2a79a` | 4 | 0.00 | open | - | 2025-12-15 |
| `yimingzhang/novelty-bench` | noveltybench (open_ended) | ok | `8d78adfc3896` | 316 | 1.87 | open | - | 2026-09-10 |

**Discovery searches** (reported only; nothing here is used until reviewed)

- model search author=`allenai`, query=`RL-Zero` (Olmo 3 and Olmo 3.1 RL-Zero variants): 7 hit(s)
  - `allenai/Olmo-3-7B-RL-Zero-Code` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-RL-Zero-General` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-RL-Zero-IF` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-RL-Zero-Math` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-RL-Zero-Mix` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3.1-7B-RL-Zero-Code` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3.1-7B-RL-Zero-Math` (modified 2026-06-25, gated: no)
- model search author=`allenai`, query=`Olmo-3.1-7B` (Olmo 3.1 7B releases): 2 hit(s)
  - `allenai/Olmo-3.1-7B-RL-Zero-Code` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3.1-7B-RL-Zero-Math` (modified 2026-06-25, gated: no)
- model search author=`allenai`, query=`Olmo-3-7B` (all Olmo 3 7B repos (catch renamed stages)): 14 hit(s)
  - `allenai/Olmo-3-1025-7B` (modified 2026-04-21, gated: no)
  - `allenai/Olmo-3-7B-Instruct` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-Instruct-DPO` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-Instruct-SFT` (modified 2026-01-05, gated: no)
  - `allenai/Olmo-3-7B-RL-Zero-Code` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-RL-Zero-General` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-RL-Zero-IF` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-RL-Zero-Math` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-RL-Zero-Mix` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-Think` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-Think-DPO` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3-7B-Think-SFT` (modified 2026-01-05, gated: no)
  - `allenai/Olmo-3.1-7B-RL-Zero-Code` (modified 2026-06-25, gated: no)
  - `allenai/Olmo-3.1-7B-RL-Zero-Math` (modified 2026-06-25, gated: no)

**Result:** all required repos are reachable with the current token.
