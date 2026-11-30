# OBSERVATIONS.md

Results and surprises, dated. No experimental results exist yet; everything below is from Hub
metadata and the literature check. Anything not checked first-hand is marked UNVERIFIED.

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
