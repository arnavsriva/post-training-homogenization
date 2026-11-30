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
- License: the dataset card has **no license field**. The code repo
  github.com/novelty-bench/novelty-bench is MIT (GitHub API, 2026-11-28). The `wildchat` prompts
  come from WildChat, which has its own terms. **UNVERIFIED**: those terms; check before
  redistributing any wildchat prompt or generation.
- Official protocol per the card: 10 samples per prompt, max_tokens 2048.

### D-021 MATH-500 license. OPEN (low risk)
- `HuggingFaceH4/MATH-500` has no license field on its card. **UNVERIFIED**: the upstream MATH
  dataset license. We only evaluate on it and will not redistribute problems; confirm before
  releasing generations that quote problems.

### D-022 Dependency pins follow vLLM's. ADOPTED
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

### D-032 Prompt formats live in `configs/prompts.yaml`; code prompts copy EvalPlus. ADOPTED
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

### D-034 vLLM API checked against v0.34.0 source; entropy = top-20 truncated raw entropy. ADOPTED (resolves Q-003)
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

### D-035 Shard layout, resume rule and seeds. ADOPTED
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

---

## C. Open questions that need the author (2026-11-28)

- **Q-001 Truncation at 4096 tokens.** Olmo 3 Instruct ships `max_new_tokens` 32768 and the
  RL-Zero models were trained for long reasoning; some MATH-500 samples will hit the cap.
  Proposal: store `finish_reason`, report the truncation rate per model x task, and treat
  truncated samples as incorrect in pass@k but exclude them from strategy clustering.
- **Q-002 Prompt format for base models.** `Olmo-3-1025-7B` and `Llama-3.1-8B` have no chat
  template (verified: Ai2 removed `chat_template.jinja` from the Olmo base on 2025-12-03).
  The base -> SFT transition therefore changes both weights and prompt format. Options: a fixed
  plain-text completion template for base models, plus an ablation that runs SFT with the same
  plain template to size the format effect.
  Update 2026-11-30: implemented as proposed (`prompt_format: plain` on base stages,
  templates in `configs/prompts.yaml`, D-032). An experiment can override a stage's format
  (`prompt_format:` on a model entry) for the ablation. The ablation itself is not yet
  scheduled.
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
- **Q-006 Budget estimate (rough, UNVERIFIED until measured).** RQ1 + RQ3 + RQ4 need about
  18 models (8 lineage stages, 8 extra RL checkpoints, 2 RL-Zero). With 1,142 prompts (164 + 378
  + 500 + 100 curated NoveltyBench), k = 16 and 2 decoders, that is ~658k samples. At an assumed
  ~350 output tokens each, ~230M output tokens; at an assumed 1,000 tok/s aggregate, ~64
  GPU-hours before RQ5. The real throughput must come from the first Colab run.
  Update 2026-11-28 (D-031): Think-SFT adds a 19th model, and the RQ5 grid and RQ2's k = 64
  subset come on top. Re-estimate after the throughput run (Q-009).
- **Q-007 Olmo 3 7B is KV-cache-bound on an L4.** Its config has 32 KV heads (full MHA):
  512 KiB of bf16 KV cache per token, vs 128 KiB for Llama 3.1 8B (8 KV heads). After 14.6 GB of
  weights, an L4 holds roughly 11k cached tokens, i.e. low concurrency. Prefer A100 sessions
  for Olmo runs. An fp8 KV cache would also change numerics, so treat it as forbidden under
  D-012 unless the author decides otherwise.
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
- **Q-010 Tulu 3 and the BOS token (added 2026-11-30).** Tulu 3's chat template has no
  `bos_token`, so its chat inputs start without `<|begin_of_text|>`. Our tokenization matches
  transformers' own `apply_chat_template(tokenize=True)` exactly, but whether Tulu was *trained*
  with a BOS token is UNVERIFIED; its model card does not mention BOS. The Llama-3.1-8B base,
  in plain format, does get BOS from its tokenizer. Check open-instruct's training
  tokenization before the Tulu runs.
- **Q-011 RL-Zero prompting (added 2026-11-30; blocks the RL-Zero runs).** Neither RL-Zero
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
