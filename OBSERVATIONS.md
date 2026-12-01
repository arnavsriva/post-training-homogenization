# OBSERVATIONS.md

Results and surprises, dated. No study results exist yet; entries are from Hub metadata, the
literature check and pipeline smoke runs. Anything not checked first-hand is marked UNVERIFIED.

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
