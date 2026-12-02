# OBSERVATIONS.md

Results and surprises, dated. No study results exist yet; entries are from Hub metadata, the
literature check and pipeline smoke runs. Anything not checked first-hand is marked UNVERIFIED.

## 2026-12-01: truncation policy (D-045) on the CPU smoke run (no study results yet)

- **Re-verified under D-045, the smoke verdicts change only in how truncation is counted.**
  The 6 passes and 67 test-level failures are the same. 14 of the 23 earlier extraction
  failures were truncated samples and are now `truncated_no_answer`: 11 MATH-500 samples with
  no final answer, and 3 HumanEval+ functions cut off mid-body. The 9 extraction failures left
  are in finished outputs: the 8 MBPP+ `bell_number` renames and 1 chat HumanEval+ program with
  an unclosed parenthesis that ended at the `\nprint(` stop string.
- **The completeness rule changed no math verdict here.** The 6 truncated base few-shot
  MATH-500 samples that already had an answer had it in a closed box, so they are still graded
  (all wrong). None ended in a bare "the answer is ...".
- **Truncation rates at 384 tokens** go from 0 (MBPP+, both formats) to 0.75 (base few-shot
  MATH-500, native). 7 of 12 cells are above 5%. `status.py` queues one rerun config for the
  model: 4 prompts (2 HumanEval+, 2 MATH-500). At 4096 new tokens it would need
  max_model_len 5076 (longest input 980 tokens, base few-shot).
- **The rerun path works end to end on CPU.** The rerun budget was set to 768 tokens in a
  scratch settings file (the repo default is 4096, too slow on a laptop CPU). It covered 4
  prompts x 2 formats x 2 decoders x k = 4 = 64 samples, with 9.5 min of generation.
  - All 64 rerun samples reproduce their original text up to the old cutoff and then continue
    it (same seeds, CPU backend). The comparison therefore changes only the budget.
  - After swapping the reruns in, 11 samples in the flagged cells still hit 768 tokens. 5 of
    them are the base few-shot MATH-500 run-ons below.
  - pass@k changed in one cell only: chat MATH-500 deployed, where pass@1 went from 0.125 to
    0.25 and pass@4 from 0.50 to 1.00. With 2 prompts, nothing falls outside the original's
    CI.
- **Grading cut no base few-shot sample at a stop sequence** (`stop_cut` is 0 everywhere).
  The backend already stops at those strings. The cut only matters for a stop string added
  after generation.
- **Base few-shot MATH-500 run-ons slip past the stop string.** 8 of 16 base few-shot
  MATH-500 samples hit the budget. In 6 of them the model closed its `\boxed{}` answer and then
  went straight on with another problem's solution, often an exemplar's ("To determine the
  value of f(-2) + f(-1) + f(0)..."). It never wrote the `\nProblem:` header that the stop
  string catches.
  - Under D-045 as built, these samples count as truncated. They are graded on their last box,
    which here is still their own answer, because the run-on was cut before it boxed anything.
  - A run-on that reaches its own box would be graded on the other problem's answer.
  - A grading-cut option is in D-045 (PROPOSED). The smoke model is a 0.5B instruct model in a
    format it was not trained for, so how often Olmo/Llama base models do this is UNVERIFIED
    until the throughput run.

## 2026-12-01: task loaders and verifiers (CPU smoke only; no study results yet)

- **The EvalPlus harnesses on the Hub mostly hold, with two exceptions.** Running every
  reference solution (HumanEval+ prompt + canonical solution, MBPP+ `code`) through its
  published `test` harness on the laptop passes 540 of 542:
  - HumanEval/32 (`find_zero`): the published check is broken. It raises `TypeError: Value
    after * must be an iterable, not float` for the reference itself. Patched to EvalPlus'
    own rule (D-041).
  - Mbpp/590 (`polar_rect`): the output compares nested floats exactly, and this machine
    (macOS arm64) computes 38.85387210404512 where the published expected value is
    ...511. It is platform-dependent, so the verifier checks each reference on the verifying
    machine and drops prompts whose reference fails. Whether it passes on Colab's Linux is
    UNVERIFIED until the network test runs there.
- **Reference runtimes** (whole suite, subprocess included, 8 parallel workers): median 0.08 s,
  p95 0.14 s, max 7.4 to 7.6 s (Mbpp/599). With the default factor 4 and the 4 s floor, almost
  every program gets a 4 s limit.
- **MATH-500 on the Hub is byte-for-byte the PRM800K test split** (all 500 rows, every field),
  and **NoveltyBench `curated` is the authors' `data/curated.jsonl`** (100 prompts, six
  categories). All 500 MATH-500 reference solutions extract and verify. The gold answers are
  copied from the solutions' last box, so this checks extraction, not the equivalence checker.
- **Smoke verification table.** Qwen2.5-0.5B-Instruct; 2 prompts per task x k = 4 x 2 decoders
  x 2 formats; 384 output tokens, raised from 48 (D-043). The model is a pipeline test, not a
  result:

  | format | task | samples | pass | fail | extraction failed | main failures |
  |---|---|---|---|---|---|---|
  | chat | HumanEval+ | 16 | 1 | 12 | 3 | 11 wrong answer, 3 syntax error (truncated) |
  | chat | MBPP+ | 16 | 0 | 8 | 8 | 8 missing entry point |
  | chat | MATH-500 | 16 | 3 | 4 | 9 | 9 no answer (all truncated) |
  | base_fewshot | HumanEval+ | 16 | 0 | 15 | 1 | 14 wrong answer |
  | base_fewshot | MBPP+ | 16 | 0 | 16 | 0 | 14 wrong answer, 2 runtime error |
  | base_fewshot | MATH-500 | 16 | 2 | 12 | 2 | 12 wrong answer |

  6 of 96 samples pass; 23 are extraction failures.
- **The chat-vs-base gap in MBPP+ extraction failures is a naming effect.** All 8 chat MBPP+
  extraction failures are Mbpp/608: in chat format the model names the function `bell_number`,
  while the harness calls `bell_Number`, which the prompt's example assert shows. In the
  few-shot completion format it keeps the given name. MBPP's irregular names will add
  `missing_entry_point` failures that depend on the format, not the skill; report them apart
  (this is why the taxonomy exists).
- **Truncated samples can still carry an answer:** 6 of 16 base_fewshot MATH-500 samples hit
  the 384-token limit after stating an answer, and were judged (all wrong). Truncation and
  extraction failure are different things, which Q-001's policy must take into account.
- **Verification is cheap.** The 96 smoke samples, including the reference checks, took about
  3 s on 18 workers. A clean environment from `requirements-verify.txt` (no torch) with 2
  workers gives identical verdicts, apart from timing fields.

## 2026-12-01: generation engine to the author's spec (CPU smoke only; no study results yet)

- **Renormalized top-20 entropy also underestimates the exact entropy, and more so when the
  model is less certain.** CPU smoke run (Qwen2.5-0.5B-Instruct, 4 tasks x 2 prompts x 2
  decoders x k = 4, both formats, 48 tokens; 5,854 generated tokens):
  - chat: mean 0.494 nats renormalized, 0.563 exact, 0.484 truncated; mean tail mass 1.0%.
  - base_fewshot: 0.841 renormalized, 1.054 exact, 0.799 truncated; mean tail mass 3.3%.
  - Per token, renormalized minus exact has mean -0.14, 5th percentile -0.84, 95th percentile
    0.00. One sample's mean is off by 1.56 nats.
  The bias compresses differences between flat and peaked distributions (D-038). Check it on
  the 7B models before relying on it for RQ3.
- **The same instruct model is much less certain in the few-shot completion format:** share of
  tokens above 1 nat 0.20 in chat vs 0.37 in base_fewshot (exact entropy 0.56 vs 1.05). That
  is the size of effect the format control (D-036) exists to measure; here it is one 0.5B model
  and 48 tokens, so it says nothing yet about Olmo or Tulu.
- **Few-shot inputs fit, but they shrink the output budget on MATH-500** (Olmo 3 and Llama 3.1
  tokenizers): the longest base_fewshot inputs are HumanEval+ 824, MBPP+ 395, MATH-500 1,680
  and NoveltyBench 158 tokens, against 470, 213, 807 and 85 for Olmo 3 Instruct chat (Q-012).
- **Publisher-recommended decoding** (pinned cards and `generation_config.json`): Olmo 3
  Instruct/Think T 0.6 / top_p 0.95; Tulu 3 and Llama 3.1 8B T 0.6 / top_p 0.9; Olmo 3 base and
  all RL-Zero models recommend nothing. Tulu 3's card lists "Generation Temperature: 1.0", but
  that is a PPO training setting (D-037).
- The smoke run took 2 min 14 s on the laptop CPU (130 s of generation at 45 tok/s). The
  usage log recorded no GPU and therefore `est_units: null`, as designed.

## 2026-11-30: generation pipeline built (CPU smoke only; no study results yet)

- **CPU smoke run works end to end** (Qwen2.5-0.5B-Instruct, transformers backend, 4 tasks x 2
  prompts x 2 decoders x k = 4, 48 tokens). It wrote 64 records in 51 s at about 60 tok/s on
  the laptop CPU. A re-run loaded nothing and took 0.7 s. A deleted shard came back with
  identical texts and entropies. These numbers say nothing about Colab throughput.
- **Top-20 truncated entropy underestimates the exact entropy noticeably** on the smoke run
  (64 samples, Qwen 0.5B, 48 tokens): mean 0.51 vs 0.59 nats exact. The mean tail mass outside
  the top 20 is 1.0% (max 6.5%), and one sample's gap is 0.50 nats. The bias is largest at
  high-entropy positions, so it may differ by stage (base models are flatter). Check it on the
  7B models before relying on top-20 entropy for RQ3 (D-034).
- **transformers 5.x silently fills unset sampling fields from generation_config.json.**
  Qwen2.5-0.5B-Instruct ships repetition_penalty 1.1, top_k 20, top_p 0.8 and T 0.7. That is
  why the CPU backend has its own sampling loop (D-033).
- **The HF mirrors of EvalPlus match the official releases:** HumanEval+ exactly; MBPP+ once
  source URLs are removed from 18 descriptions (D-032).
- **Chat templates differ in ways that touch the study** (rendered with
  `scripts/preview_inputs.py`, tokenizers only):
  - Olmo 3 Instruct SFT/DPO/final inject a default "function-calling assistant" system
    prompt, while Think-SFT injects a different "You are Olmo..." one (Q-008).
  - Tulu 3's template has no BOS token (Q-010).
  - RL-Zero-Math's template is a math-only plain wrapper that ends in an "Answer:"
    instruction, and RL-Zero-Code opens a `<think>` block (Q-011).

## 2026-11-28: Hub and literature checks (no generations yet)

- **Possible scoop.** Karouzos, Tan & Aletras (arXiv 2604.16027, April 2026) already attribute
  diversity loss per stage on Olmo 3 7B, with K = 16 and code/math/open-ended tasks. For
  Instruct, SBERT diversity loss as a share of base is SFT 38%, DPO 23%, RL 5%; RL-Zero keeps 93%
  (their Table 1). Work stopped per the brief; see D-030.
- **The lineage is not what the Hub metadata says.** Olmo 3 Instruct-SFT is warm-started from
  Think-SFT (Olmo 3 report, Sec. 5.2.2), while its card metadata names the base as parent (D-029).
- **The released Olmo-3-7B-Instruct is not `step_400`.** Its weights match none of the eight
  `step_` branches; they come from a commit titled "Upload checkpoint from step 450" (D-019).
- **Weights have not changed since release.** The 2026-06-25 commits on many Olmo 3 repos are
  README/parameter-count edits; LFS weight hashes are unchanged (D-018).
- **The "deployed" decoder differs by lineage.** Olmo 3 ships T 0.6 / top_p 0.95, Tulu 3 ships
  T 0.6 / top_p 0.9 (D-025).
- **Tulu 3's RLVR trained only on GSM8K, MATH and IF data**, so its DPO -> RLVR code transition
  is off-target (D-027).
- **Olmo 3 7B uses full multi-head attention** (32 KV heads): 4x the KV cache per token of Llama
  3.1 8B. Expect low concurrency on an L4 (Q-007).
- **RL-Zero checkpoint branches are irregular.** Olmo-3.1-7B-RL-Zero-Code mixes zero-padding
  (`step_700`, `step_0800`) and skips steps (no 750, 950, 1550, 1650, 1800, 1850). Always sort
  branches by parsed step number, never by string.
- **Think-SFT always opens a reasoning trace.** Its chat template ends the generation prompt
  with `<think>`, and it ships `max_new_tokens` 32768. Karouzos et al. sample with a
  32,768-token length and also prefill an empty think block ("Think-not-thinking"). Under our
  4096-token cap, Think-SFT needs that prefill (Q-008).
- **Prior results disagree on which stage dominates.** SFT (Parikh 2026; Fortier et al. 2026),
  DPO for Instruct (Karouzos et al. 2026), or preference tuning raising diversity among valid
  outputs (Shypula et al. 2025). The disagreement is a possible contribution in itself.
