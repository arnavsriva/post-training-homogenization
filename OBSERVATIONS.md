# OBSERVATIONS.md

Results and surprises, dated. The first study results are the pilot's (2026-12-20). Earlier
entries are from Hub metadata, the literature check and pipeline smoke runs. Anything not
checked first-hand is marked UNVERIFIED.

## 2026-12-23: D-080's name-tolerant regrade on the real verdicts; D-079 in the metrics

- **Run** on the laptop (CPU): `python -m homog.verify --name-tolerant` for `core` and
  `rl_trajectory`. It wrote `verdicts/<run>_name_tolerant/`: 20 code units for core and 12
  for the trajectory.
  - Pushed to the Modal Volume (adds only), together with core's 8 sanity-check reports, which
    the last push had left out.
  - `check_copies.py --modal`: both copies match (core 88 units, rl_trajectory 54).
- **Variants are rare outside Tulu**:
  - HumanEval+ has none: one in Olmo Instruct step 050, which fails anyway.
  - Llama base: 68 samples (native); RL-Zero Code: 75 (Olmo 3) and 52 (3.1); the Olmo Instruct
    RL steps: 130-146 of 2,400.
- **Renamed samples fail often**: 39-47% of Tulu's variants pass once renamed (249 of 569 for
  DPO native). The rest are wrong anyway.
- **DPO about doubles the variant rate** (Tulu native: 264 for SFT, 569 for DPO, 624 for
  final, of 6,000 samples).
  - So the exact-name grade understates the SFT -> DPO change in MBPP+ pass@1: +1.3 points
    exact, +3.8 tolerant (point estimates).
  - The final RLVR step changes pass@1 by +0.6 exact and +1.1 tolerant.
- **D-079 has not run on real data yet**: no metrics exist on the Volume. Only the pilot has
  metric units, on Drive, under `metrics-2`.

## 2026-12-23: The first real verdicts (core and rl_trajectory); D-078's reasoning cutoff

- **Built** on the laptop (CPU, macOS arm64, 8 workers) from the laptop copy:
  - 30 verdict units for `core` and 18 for `rl_trajectory`, under D-077 and D-078.
  - Pushed to the Modal Volume with `sync_results.py --drive-to-modal --drive-root
    results/<run> --only verdicts/<run>` (adds only, never overwrites).
  - `check_copies.py --modal`: all copies match (core 68 units, rl_trajectory 42).
  - Drive does not have them yet: the laptop has no Drive mirror, so `--modal-to-drive` on
    Colab brings them down.
- **Where the reasoning ends** (the evidence for D-078's undelimited rule):
  - **Code**: in finished RL-Zero Code samples, exactly one fenced block appears in 95.5% /
    97.3% (Olmo 3, HumanEval+ / MBPP+) and 98.8% / 99.0% (3.1). Drafts are in prose.
  - **Math**: in finished RL-Zero Math samples, the last answer is followed by a median of 3
    characters. In truncated ones it is followed by a median of 916 (Olmo 3) and 953 (3.1)
    characters: "Wait, let me double-check", or a fresh "clean" solution.
  - The report's math prompt asks for the answer on the last line (Figure 37). It also says
    RL-Zero 3.1 trained at 16K completion length instead of 12K, without masking truncated
    sequences (Appendix A.6.4). That fits Olmo 3 RL-Zero being the longer-winded of the two.
- **Affected samples**:
  - The grade changes for 33.7% / 32.8% (Olmo 3 RL-Zero Code), 31.9% / 26.8% (3.1), and 14.8%
    / 15.9% (RL-Zero Math) of samples.
  - It changes for none in the chat and base cells (Tulu, Llama base, Olmo Instruct steps).
  - Tables in D-078.
- **pass@1 under D-078** (lenient in brackets):
  - Olmo 3 RL-Zero Code: 29.7 (51.6) on HumanEval+ and 35.6 (55.0) on MBPP+.
  - Olmo 3.1 RL-Zero Code: 21.5 (45.1) and 37.6 (53.4).
  - RL-Zero Math: 59.5 (69.3) and 58.9 (70.7).
  - Olmo 3.1 RL-Zero Code's pass@16 on HumanEval+ falls from 77.6 to 46.0: 81% of its samples
    hit the 2048-token cap.
- **Sanity checks (D-066)**: all eight models end at `warn`, and no lineage stops.
  - Truncation warnings: every RL-Zero cell (40-81%), and Tulu base math deployed (7%).
  - Extraction warnings: Llama base math (23% / 28%), Tulu base MBPP+ native (7%), and Tulu SFT,
    DPO and final MBPP+ (9-25%).
  - The checks now grade with the model's D-077 rule. Before, they would have read Olmo 3
    RL-Zero Code's finished answers as empty.
  - Tulu's MATH-500 pass@1 matches the card within the loose bound (DPO 0.437-0.442 against
    0.420; final 0.458-0.464 against 0.437).
- **Tulu renames MBPP+ functions** (Q-017, resolved as D-080):
  - Of Tulu's MBPP+ extraction failures, 847 (SFT), 1,446 (DPO) and 1,420 (final) of 6,000
    native samples are `missing_entry_point`. EvalPlus' tests call the exact name, so these
    fail.
  - Only 264, 569 and 624 of them are the same name in another case or with other underscores
    (`differ_at_one_bit_pos` for `differ_At_One_Bit_Pos`). The rest name the function
    themselves (`remove_first_last_char` for `remove_Occ`), although the prompt's assert shows
    the name. Results in D-080.
- **One MBPP+ prompt is dropped**: its reference solution fails on this machine, so pass@k uses
  374 of 375 prompts. Prompts with a failing reference are left out of pass@k (D-044).

## 2026-12-23: Q-014 regrade of the RL-Zero cells on CPU (D-077, Q-015)

- **Setup**:
  - Regraded from the laptop copy `results/core` (hash-matched to the Volume, 2026-12-21).
  - All prompts, native decoding (T 1.0), 2048 new tokens for code and 4096 for MATH-500.
  - Verdicts went to scratch roots only; no copy of the results was written.
  - Rule (b) is D-077's `whole_text_last_answer`.
- **Olmo 3 RL-Zero Code**: D-064 finds almost no answers; (b) finds them. The full table is in
  D-077.
  - pass@1 under D-064: 0.3% (HumanEval+) and 0.1% (MBPP+). Under (b): 51.7% and 55.0%.
  - pass@16 under D-064: 4.3% and 1.9%. Under (b): 87.0% and 81.6%.
  - Extraction failures among finished samples: 99.6% and 99.9% under D-064, against 3.0% and
    10.2% under (b).
- **Glued fences**:
  - The first pass of (b) left 960 MBPP+ samples with "no complete code block". The model ends
    its reasoning with the fence glued to the sentence ("...work as expected.```python").
  - Treating such a fence as a fence of its own brought that to 2 and raised MBPP+ pass@1 from
    41.2% to 55.0% (HumanEval+: 47.7% to 51.7%). This is in D-077's rule.
  - Glued fences in the local code cells: Olmo 3 RL-Zero Code 5.3% / 18.4% (HumanEval+ /
    MBPP+), Olmo 3.1 RL-Zero Code 0.5% / 1.0%, Tulu SFT MBPP+ native 5 of 6,000, and every
    other cell 0.
- **What (b) still fails** (MBPP+):
  - 226 `missing_entry_point`. In 60 the last block defines a case or underscore variant of the
    name, in 160 another function name, and in 6 no function. Only 4 have an earlier block that
    defines the right name.
  - MBPP+ fixes the function name only in its test asserts, so a renamed function is a real
    failure.
- **Olmo 3.1 RL-Zero Code**: (b) agrees with D-064 within 1 point (45.1 vs 45.8, 53.3 vs 54.3),
  so it keeps D-064.
- **RL-Zero Math**: no change is needed.
  - Neither template opens a block.
  - pass@1 is 69.3% (Olmo 3) and 70.7% (3.1); pass@16 is 87.9% and 87.1%.
  - Extraction failures: 1 and 0 finished samples; truncation is 25%.
- **Ai2's numbers**: none are comparable.
  - The Olmo 3 report (arXiv 2512.13961) shows train reward only for RL-Zero Code (Figure 24),
    and AIME 2024/2025 for RL-Zero Math (Figures 24, 38, 39).
  - Its RL-Zero evaluation uses 32K-token responses at T 1.0 (Section 6.1). Training used
    16,384-token responses (Table 49), against our 2048-token code budget (D-072).
  - The HF cards have no scores.
- **Truncation dominates the RL-Zero Code cells**: 69% (HumanEval+) and 60% (MBPP+) of samples
  hit the cap.
  - About half of HumanEval+ pass@1 comes from truncated samples whose passing code is a
    function written mid-reasoning (Q-015).
  - If every truncated sample failed, pass@1 would be 24.5% and 30.9% (Olmo 3, (b)), and 18.3%
    and 33.9% (Olmo 3.1, D-064).
- **Side by side**: `outputs/q014/rlzero_code_samples.html` (local, gitignored) holds 20 random
  samples (seed 20261223, 10 per task) with the code each rule extracted.
  - D-064 extracts code from 1 of the 20, a wrong answer.
  - (b) passes 11 and fails 4 (3 wrong answers, 1 missing entry point). It finds no answer in 5
    truncated samples. 6 of the 11 passes come from truncated samples.

## 2026-12-21: The Modal share's generations (D-075; first checks, no verdicts yet)

- **Jobs**: 16 done and 6 moved to Colab; every finished call exited 0, and none was lost
  or failed.
  - **Spend**: $73.27 metered, tests included; the bill showed $75.33 at 12:31 UTC, with
    the 12:00 hour still open. The gap is container start-up and the CPU calls (plan,
    check, inventory).
  - **Other apps**: the workspace's other app billed $44.92 the same day, outside this
    project's cap.
  - **Moved to Colab (6)**:
    - the decoding sweep x4: its allowance rose to $43.36 once Olmo was measured, against
      $31.46 left;
    - trajectory step_050 and step_300: each stopped at its $2.37 allowance, with one
      NoveltyBench shard (50 prompts) left.
  - **Preempted**: step_250 at 08:42 UTC; Modal's restart resumed from its shards.
- **Costs** (metered) and durations:

  | Job | Cost | Duration |
  |---|---|---|
  | Tulu native (base, SFT, DPO, final) | $1.50, $1.65, $2.93, $2.29 | 19-37 min |
  | RL-Zero Code (Olmo 3 / 3.1) | $6.26 / $6.10 | 77-79 min |
  | RL-Zero Math (Olmo 3 / 3.1) | $14.81 / $14.90 | 3 h 8 min |
  | Trajectory (finished) | $2.06-2.21 | 26-28 min |
  | Tulu deployed (base, SFT, DPO, final) | $1.54, $1.75, $2.08, $2.36 | 19-30 min |

- **The admission stalled** at 11:17 UTC. The last pass rejected the sweep and left Tulu
  deployed waiting, with nothing left to run the admission again. Fixed (D-075) and resumed
  at 11:50 UTC; Tulu deployed finished at 12:21 UTC.
- **Completeness**: every finished unit has all its shards and exactly prompts x 16 samples,
  with no duplicate (prompt, sample) keys. Every record says `modal`, an H100 80GB HBM3 and
  the pinned SHA.
- **Truncation**:
  - Native: below 0.5% in every Tulu and Llama base cell.
  - Deployed (T 0.6, top_p 0.95): higher on MATH-500, where the model falls into loops more
    often.
    - Llama base: 6.9%, against 0.4% native.
    - Tulu SFT: 2.5%, against 0.2%.
    - Tulu DPO and final: 0.4-0.6%.
    - Code and NoveltyBench: 0.0-0.8%.
  - Trajectory: 1-3% on code and 9-10% on MATH-500 (at 4096, so D-045 queues no rerun).
  - RL-Zero: 60-81% on code at 2048, 40% on MATH-500 at 4096.
- **RL-Zero outputs**:
  - **Olmo 3 RL-Zero Code**: its template opens `<think>`, which it almost never closes:
    49 of 8,576 samples. Under D-064 it scores pass@1 0.006 / 0.000 on the first 10 HumanEval+
    / MBPP+ prompts, yet 39% / 48% of its samples hold a complete code block (Q-014).
  - **Olmo 3.1 RL-Zero Code**: 0.69 / 0.48 on the same prompts. Its template's odd fence
    (```` ```\npython ````) was never copied (0 samples), so the grading risk noted at preview
    did not occur.
  - **RL-Zero Math (Olmo 3 / 3.1)**: 0.61 / 0.64 on its first 10 prompts.
    - It often opens with a fragment that continues its template's last sentence (" tag, in
      $(...) format:").
    - Its truncated samples are often `$ $ $` loops.
  - These are 10-prompt spot checks (CIs ±0.2-0.3). The full verification runs on the CPU
    runtime.
- **The trajectory checkpoints' MATH-500 lengths**: mean 1,144-1,338 tokens, about twice
  Tulu's (609-783).
- **Copies**:
  - **The laptop copy matches the Volume**: `check_copies.py --modal`, hashed. core: 38
    units, 532 files, 1.55 GiB; rl_trajectory: 24 units, 176 files, 367 MiB.
  - **Snapshots**: `backups/core_2026-12-21.zip` (908 MiB) and
    `backups/rl_trajectory_2026-12-21.zip` (203 MiB), both verified.
  - **Drive**: still to come, from the Colab CPU session's `--modal-to-drive`.
  - **Laptop disk**: 16 GiB free (99% used).

## 2026-12-21: Full scope on two platforms; the Modal test job (D-072 to D-076)

- **Inputs at the equal budgets** (`scripts/preview_inputs.py`, every checkpoint and format of
  the four experiment configs). The longest input is Tulu base few-shot MATH-500, at 1681
  tokens. `max_model_len` 6144 therefore leaves the full 4096-token MATH-500 budget for
  every prompt.
- **RL-Zero-Mix cannot run on the pinned stack.** Its `config.json` declares
  `Olmo2RetrofitForCausalLM` (model type `olmo2-retrofit`, written by transformers
  4.54.0.dev0). transformers 5.22.2 does not recognize it, so preview_inputs fails. It is out
  (D-072). The four other RL-Zero checkpoints render.
- **Olmo 3.1 RL-Zero Code's template** asks for the solution "in form ```\npython\nCODE\n```",
  with `python` on its own line inside the fence. If the model copies that literally, the
  extracted block starts with a bare `python` line and fails with a NameError. Check the
  first shards; the fix is to grading only (`--recompute` on CPU).
- **The plan**: `configs/queue.yaml`, 154 jobs:
  - GPU: 22 on Modal and 12 on Colab;
  - CPU: 6 pending-copy jobs (filled from Colab's Olmo core), 40 verify, 40 metrics and 34
    check jobs;
  - no Colab job depends on a Modal job.
  Re-seeding with `--prune` on a fresh root added 154 jobs; a second seed added 0.
- **Projection, Colab Pro+** (status.py, pilot prior, nothing measured on the new budgets).

  | Group | A100 40GB units | L4 units |
  |---|---|---|
  | `olmo_core_native` | 23.4-81.8 | 20.3-105.5 |
  | `olmo_deployed` | 23.4-81.8 | 20.3-105.5 |
  | `think` | 19.6-85.2 | 19.6-85.2 (on an A100) |
  | **Total** (of 600) | **66.4-248.9** | **60.3-296.1** |

  - GPU hours: 12.3-46.1 on an A100 40GB, or 19.6-105.1 on an L4 (the Think-SFT and Think
    chain cells are priced on an A100 in both columns).
  - status.py prints a finish date once Colab has logged a day's pace. One A100 session at
    about 20 GPU hours a day would take 0.6-2.3 days.
- **Projection, Modal** (H100 throughput scaled from the A100 prior by spec ratios, so
  UNVERIFIED until the test job measures it).
  - 22 jobs: $24.99-99.01 and 5.3-20.9 H100 GPU hours, against $97 (the $100 cap less the $3
    reserve).
  - Per job, high end: Tulu stages $4.13 (0.87 h) each, per decoder; RL-Zero Math $10.76
    (2.27 h); RL-Zero Code $5.92 (1.25 h); trajectory steps $1.62 (0.34 h); sweep cells $5.73
    (1.21 h).
  - Simulated wall-clock under the admission rule (D-075; parallel containers, start-up and
    downloads not counted): 0.8 h at the low projection and 5.2 h at the high one. At the
    high projection `tulu3_8b/rlvr@deployed` does not fit and goes to Colab.
- **The Modal test job** (`modal run modal_app.py::test`, 2026-12-21 05:49-05:54 UTC): Tulu
  3 SFT, native, `--limit 5` (5 prompts x 16 samples per task, 320 samples), into
  `/modal_test/` on the Volume `homog-outputs`.
  - **Environment in the job image**: Python 3.12.10, vLLM 0.34.0, torch 2.14.0,
    transformers 5.22.2, numpy 2.3.5, protobuf 7.37.0, huggingface_hub 2.5.0, pydantic
    2.14.4. These are the Colab pins (D-054, D-072). `HF_TOKEN` comes from the secret.
  - **GPU**: NVIDIA H100 80GB HBM3; 1 attempt, done with complete manifests.
  - **Metered**: 247.1 GPU-s, 988 core-s and 7906 GiB-s (memory at the 32 GiB reservation;
    the cgroup peak read failed), $0.325. The projection was $0.26-0.30 and the allowance
    $0.45.
  - **Billed** (`modal billing report`, the closed 05:00 UTC hour, read at 06:11 UTC):
    - $0.369 for the test app;
    - $0.006 for a first attempt that crash-looped at container start. It read
      `configs/modal.yaml` beside `/root/modal_app.py`, where the file does not exist; it now
      reads `/repo/configs` in containers;
    - under $0.001 for each CPU call (plan, check, inventory, pack);
    - $0.376 in all today.
    The bill is $0.044 above the meter, mostly the GPU container's start before the job's
    clock (about 33 s of H100). That is about $1 over the share's 22 jobs, within D-075's $3
    reserve.
  - **Time**: model load 195.8 s, the first download of the 16 GB checkpoint into
    `homog-models` plus vLLM start-up; generation 21.9 s for 68,152 output tokens
    (**3,108 tokens/s**). By task: HumanEval+ 2,424, MBPP+ 2,400, MATH-500 3,421 and
    NoveltyBench 3,391 tokens/s.
  - **The throughput is biased low**: each task ran 80 sequences in one batch, where a full
    shard runs 800. Short code answers finish early and leave the batch mostly empty. The
    Modal projection now includes this measurement and rose from $25-99 (prior) to about
    $46-145 (sum of the plan's rows). The admission therefore starts 7 jobs at once (Tulu
    native x4, RL-Zero Code x2, Olmo 3 RL-Zero Math) and holds the rest until budget is
    released. Each full shard written during the share replaces the estimate with a
    full-batch measurement.
  - **Records**: schema 3, `platform: modal`, `gpu_name`, resolved SHA f2a0b46b0cfd. Manifests
    record max_new_tokens 2048 (code, NoveltyBench) and 4096 (MATH-500), and max_model_len
    6144. All 320 samples stopped on EOS; none were truncated.
  - **Verification on CPU** (5 prompts; not a result): HumanEval+ 58/80 pass, MATH-500 38/80,
    MBPP+ 17/80. The sanity check warned only, and with 5 prompts it cannot stop a lineage.
  - **MBPP+ extraction failures, 21/80 `missing_entry_point`**: the model renamed the
    function from the assert in the prompt. Some renames change only the case
    (`differ_At_One_Bit_Pos`, `find_Rotations`, `remove_Occ`); others are new names
    (`count_rotations`, `remove_first_last_occurrence`, ...). The prompt is EvalPlus's own
    instruction, which shows the assert with the expected name, and EvalPlus fails such
    samples too, so this is model behaviour under the published protocol, not a format bug.
    It lowers Tulu's MBPP+ pass@k. Watch whether other stages rename as often: that would be
    a stage effect on instruction following, apart from correctness.
  - **The three copies**:
    1. **Volume**: `/modal_test/core/allenai__Llama-3.1-Tulu-3-8B-SFT@f2a0b46b0cfd/<task>/native/`.
    2. **Drive**: synced with `--modal-to-drive` into a local stand-in
       (`outputs/DRIVE_STANDIN_not_google_drive/`), because Google Drive for desktop is not
       installed here; the real Drive leg runs on Colab. Verified and checked there, then
       pushed up with `--drive-to-modal` (3 verdict units, the check report and
       `usage.jsonl`; a rerun copied nothing).
    3. **Laptop**: pulled from the Volume with `modal volume get` into
       `results/modal_test/core/`.
    `check_copies.py` reports all 3 copies match: 7 units, 23 files, sha256 checked.
    `snapshot.py` wrote `backups/modal_test_2026-12-21.zip` and verified it.
  - **The Modal secret's token is rejected by the Hub.** `modal run modal_app.py::check`
    (a CPU container, after the test): `hf_token_set: true`, `hf_token_valid: false`, and
    no access to `meta-llama/Llama-3.1-8B`. The laptop's token has access (preflight,
    2026-12-21). So the test downloaded Tulu SFT (ungated) anonymously, hence the Hub's
    "unauthenticated requests" warning in the log, and the Tulu base job would fail on
    Modal. `::launch` now refuses to start until the check passes. The secret
    `huggingface-secret` needs a valid token with Llama 3.1 access (the author's action).
  - **Second test, after the author replaced the secret's token** (07:29-07:31 UTC, into
    `/modal_test_2/`; `/modal_test/` is kept as it was).
    - **Auth**: `modal token info` gives the workspace `arnavsriva9`.
    - **Token**: `::check` still finds the secret's `HF_TOKEN` rejected, HTTP 401 from
      `whoami-v2`. The token is well formed: one variable (`HF_TOKEN`), `hf_` prefix, no
      whitespace or quotes, plausible length. So the token itself is refused: revoked or
      expired, or the edit did not save. The launch stays blocked.
    - **The job**: done on an NVIDIA H100 80GB HBM3, 1 attempt. Metered: 133.8 GPU-s, 535
      core-s, 4282 GiB-s, memory peak 13.42 GiB (the new fallback reading); **$0.176**.
    - **Billed**: $0.143 at 07:31 UTC, before the 07:00 hour closed.
    - **Speed**: 67,903 output tokens in 21.7 s, **3,128 tokens/s**, the same as the first test.
    - **Load**: 88.4 s from the model cache, against 195.8 s for the first run, which
      included the download into `homog-models`. The 16 GB download therefore took about
      107 s (~150 MB/s).
    - **Copies**: synced to a fresh Drive stand-in, pulled to `results/modal_test_2/core/`;
      check_copies finds all 3 copies match (4 units, 16 files).
    - **The cap counts only this project.** The same workspace runs another app,
      `mismatch-rl`, which billed $5.42 today by 07:31 UTC and was still running (1 task).
      The project's meter and the $100 cap count only `homog` jobs. A workspace-level limit
      would also count `mismatch-rl`.
  - **Third test, with a fresh token** (08:02-08:04 UTC, into `/modal_test_3/`).
    - **Token**: `::check` gives `hf_token_valid: true` (whoami HTTP 200) and `llama_ok: true`:
      the secret's token reads `meta-llama/Llama-3.1-8B@d04e592bb4f6`. The job log has no
      unauthenticated-request warning. The launch guard passes.
    - **The job**: done on an NVIDIA H100 80GB HBM3, 1 attempt. Metered: 101.5 GPU-s, 406
      core-s, 3249 GiB-s, peak 13.41 GiB; **$0.1335**.
    - **Billed**: $0.106 at 08:04 UTC, before the 08:00 hour closed. Test 2's closed hour:
      $0.186 against $0.176 metered. This project's total today: $0.669.
    - **Speed**: 64,383 output tokens in 14.4 s, **4,457 tokens/s**. By task: HumanEval+
      3,639, MBPP+ 3,480, MATH-500 5,090 and NoveltyBench 3,749. The first two tests gave
      ~3,110 on the same job; the difference between containers is UNVERIFIED (a different
      host, or warm caches).
    - **Load**: 66.1 s from the model cache (test 2: 88.4 s; test 1: 195.8 s with the
      download).
    - **Copies**: all 3 match (4 units, 16 files) after `--modal-to-drive` into a Drive
      stand-in and a pull to `results/modal_test_3/core/`.
  - **Same seeds, different samples.** Tests 2 and 3 have the same inputs (input sha256) and
    per-sample seeds, but identical texts number only 61/80 (HumanEval+), 62/80 (MBPP+),
    18/80 (MATH-500) and 37/80 (NoveltyBench). vLLM's seeded sampling is not bit-exact
    across runs: batch-dependent numerics change the logits slightly, and long outputs
    diverge most. Consequences:
    - Finished shards are never regenerated, so a resumed job never mixes two runs within a
      shard.
    - Copies (`reuse:`) are copies, not regenerations.
    - The paper can claim reproducible distributions, not bit-identical samples.
    - A Modal-vs-Colab platform effect can only be tested statistically.
  - **The Modal share launched** at 08:08 UTC, on the author's OK (`modal deploy
    modal_app.py`, then `modal run modal_app.py::launch`).
    - **Guard**: the Llama check passed first.
    - **Admitted** (14 jobs): Tulu native x4, RL-Zero x4 (Olmo 3 and 3.1, Code and Math) and
      the RL trajectory x6, with $5.10 left uncommitted.
    - **Waiting** (8 jobs): the 4 decoding-sweep jobs, for released budget; the 4 Tulu
      deployed jobs, for the first wave (`if_under_cap`).
    - **At 08:11 UTC**: 8 running and 6 queued, none failed or handed over; $1.91 metered,
      $89.98 committed.
    - **GPU limit**: the 6 queued jobs were admitted but waited for a GPU, apparently a limit
      on concurrent GPUs for the workspace (UNVERIFIED; `mismatch-rl` was running too).
    - **First shards by 08:12 UTC**: 16. Among them is the gated base
      `meta-llama/Llama-3.1-8B@d04e592bb4f6`, downloaded with the new token. Its first
      HumanEval+ shard has 800 samples, all stopped, mean 52 tokens (base_fewshot). Tulu
      SFT's first MBPP+ shard has 800 samples, all stopped, mean 86 tokens (chat). None were
      truncated.
  - **The share at 08:50 UTC.**
    - **Tulu core native done**: all 4 stages, exit 0 with complete manifests, $8.37
      metered in all:

      | Stage | Cost | Speed (tokens/s) | Wall time |
      |---|---|---|---|
      | base | $1.50 | 3,359 | 19 min |
      | SFT | $1.65 | 5,073 | 21 min |
      | DPO | $2.93 | 3,774 | 37 min |
      | final | $2.29 | 5,141 | 29 min |

      These are full 50-prompt shards, faster than the tests' 80-sequence batches.
    - **The "1 failed" in the Modal dashboard was a preemption**, not a job failure. Modal
      preempted `rl_trajectory` step_250's container at 08:42 UTC ("Container terminated
      due to preemption. Your Function will be restarted with the same input"). Its ledger
      call stopped beating at 08:41:56 after $1.11.
      - The restart resumes from the finished shards and loses at most the shard in
        progress. At 08:50 it was still waiting for a GPU slot, as was step_200: 8
        containers ran at once.
      - The ledger judges a job by its newest call, so the restart's record supersedes the
        stale one. If the restart waited past an hour, the next admission would hand the
        job to Colab while Modal still held it, and the sync would report conflicting
        shards rather than overwrite either.
    - **The decoding sweep's projection rose** to $2.03-24.94 per job (0.43-5.27 H100 h),
      priced with the running Olmo jobs' measurements (Olmo 3's full-head attention lowers
      its throughput). The high end has every T 1.2 and min-p T 1.5 sample at its cap. Each
      sweep job needs a $37.41 allowance against $16.26 free, so the sweep is admitted one
      job at a time as budget is released. What still does not fit goes to Colab.
    - **Spend**: $26.05 metered, $54.70 committed.
  - `modal volume put` without `--force` refused to replace an existing file ("already
    exists"), and the file kept its first content. The never-overwrite rule (D-076) rests on
    this.

## 2026-12-20: Think-SFT joins RQ1's main chain; projection after reordering (D-069 to D-071; no new results)

- **Inputs** (`scripts/preview_inputs.py` on `main.yaml`'s Think-SFT entry, read by hand; the
  tokenizer was already in the local Hub cache at 6ff857587e04).
  - Every input starts with the template's own system prompt, "You are Olmo, a helpful AI
    assistant built by Ai2...". Then comes the chat stages' user message (the code
    instruction with the markdown block; MATH-500's "Please reason step by step, and put your
    final answer within \boxed{}."; NoveltyBench's bare prompt). It ends in
    `<|im_start|>assistant\n<think>`. There is no code prefix and there are no stop strings.
  - Longest inputs: HumanEval+ 468 tokens, MBPP+ 211, MATH-500 827, NoveltyBench 105. At
    max_model_len 5120 every prompt gets its full budget (MATH-500 4096; the others 2048).
- **Dry run**: `main.yaml`'s Think-SFT resolves to 6ff857587e04 and plans 24 shards
  (reasoning_chat).
- **Projection after reordering** (status.py on `configs/queue.yaml`, empty output root, so
  the pilot prior in `compute.yaml`). Cumulative A100 40GB units:
  - `olmo_core_native` 23.4-81.8;
  - `tulu_core_native` 37.0-121.0;
  - `rlzero` 46.9-175.3;
  - `rl_trajectory` 55.9-197.2;
  - `decoding_sweep` 76.5-252.1;
  - `core_deployed` 103.7-330.6;
  - `think` 123.3-415.8.

  On the L4 the total is 102.1-589.8. Think-SFT and the Think chain are priced on the A100
  there, since they need one. The warning fires: at the high estimate the 100 units run out
  in `tulu_core_native`, at the low estimate in `core_deployed`. The full table and what
  changed against D-062 are in D-069.
  - The ranges for reasoning cells (Think-SFT, Think-DPO, Think, RL-Zero) are not
    measurements. They run from the pilot's longest mean lengths to every sample at its cap,
    at MATH-500's throughput. No pilot cell reasoned in a think block.
- **CPU smoke of the changed groups** (`olmo_core_native`, `decoding_sweep`, `think`; tiny
  model, `--limit 2`, D-068): 56 of 56 jobs done, 0 failed, no retries, about 35 min.
  - Think-SFT ran in reasoning_chat at the smoke's doubled model budget (96 tokens per
    sample). Its check reports the new "in reasoning" rate. That rate is 0% here, because
    Qwen's template opens no `<think>` block; the unit tests cover an open block.
  - The sweep's native cells were again copied from core (0.0 min each), so reuse survives the
    new fingerprint inputs.
  - `scripts/rq1_report.py` on the smoke's metric records gives 5 stages and 4 transitions per
    domain for Olmo, with `token_entropy` and the `full_*` view. The Think chain picks up core's
    Think-SFT records. The CSVs and figures are written. The values mean nothing (one tiny
    model plays every stage), so they are not reported.

## 2026-12-20: The full experiment set resolves, renders and runs end to end on CPU (D-062 to D-068; no new results)

- **Dry runs** (`python -m homog.generate --dry-run`; every SHA resolved on the Hub):
  - `main`: 48 shards for each Olmo and Tulu model, 12 for RL-Zero-Code and 10 for
    RL-Zero-Math.
  - `rl_trajectory`: 11 per checkpoint. The six branches resolve to the SHAs in DECISIONS
    section D (e.g. step_050 = 79da5cf97ea7).
  - `decoding_sweep`: 55 per model.
  - `think`: 24 per model.
- **Inputs** (`scripts/preview_inputs.py`, read by hand). The preview now honours a model's
  `tasks:`.
  - RL-Zero-Code: the template's default system prompt, the raw HumanEval+/MBPP+ text, then
    `<|im_start|>assistant\n<think>`. The model sees no instruction beyond the docstring or the
    task's assert line.
  - RL-Zero-Math: its "Solve the following math problem step by step ... Answer: $Answer"
    wrapper around the raw problem, with no chat markers.
  - Think-SFT in raw_chat: "You are Olmo, a helpful AI assistant built by Ai2...", then
    `<think>`.
  - Input lengths stay small (longest 827 tokens, MATH-500), so the output budget is
    3,269-4,028 tokens.
- **Card numbers for the sanity checks** (`configs/checks.yaml`, read from the READMEs at the
  pinned revisions). The full mapping is in D-066.

  | Checkpoint | HumanEval+ | MBPP+ | MATH (row label) |
  |---|---|---|---|
  | Olmo 3 Instruct-SFT | 69.8 | 56.5 | 65.1 ("MATH") |
  | Olmo 3 Instruct-DPO | 72.9 | 55.9 | 79.6 |
  | Olmo 3 Instruct | 77.2 | 60.2 | 87.3 |
  | Olmo 3 1025 7B base | 49.1 (HumanEval) | 43.6 (MBPP) | - |
  | Tulu 3 SFT 8B | 81.4 (pass@10) | - | 31.5 (4-shot CoT, Flex) |
  | Tulu 3 DPO 8B | 78.6 (pass@10) | - | 42.0 |
  | Tulu 3 8B | 79.2 (pass@10) | - | 43.7 |

  - Against these, the pilot's native pass@1 would pass everywhere except Instruct-SFT on
    HumanEval+: 0.589 against 0.698, a warning, not a stop. That gap is likely the decoding (T
    1.0 here; the cards state no decoding) and is UNVERIFIED as a cause.
  - The RL-Zero cards have no benchmark table.
  - The Think cards report much higher scores (e.g. Think MATH 95.1) with long reasoning. They
    are not comparable at 4096 tokens.
- **Budget** (`scripts/status.py` on an empty output root, pilot prior; A100 units, from
  Instruct-SFT's lengths to Instruct's):
  - The whole plan: 101.2-282.8 (L4: 78.0-452.0).
  - Cumulative after each group:
    - Olmo core native 13.6-39.2;
    - RL trajectory 22.6-61.1;
    - decoding sweep 43.2-116.1;
    - Tulu core native 56.8-155.3;
    - RL-Zero 60.4-165.2;
    - core deployed 87.6-243.6;
    - Think 101.2-282.8.
  - status.py warns at once: the high end runs out in the decoding sweep, and the low end in
    the optional Think group.
  - These are prior-based. The first Olmo core jobs replace them with measured rates and
    lengths.
- **CPU smoke of the whole queue** (D-068, `--limit 2`, 48 new tokens, Qwen2.5-0.5B-Instruct
  for every stage).
  - All 146 jobs finished, none failed, in 65 min of job time on the laptop:
    - 38 generate, of which 6 are copies;
    - 38 verify;
    - 32 checks;
    - 38 metrics.
  - The copies: 768 samples (trajectory DPO and final, the sweep's native on four stages),
    each identical in text and seed to its core record. None loaded a model.
  - All 32 checks ended at "warn", mostly from truncation at 48 tokens. With 2 prompts a cell
    cannot stop a lineage.
  - The raw_chat cells (RL-Zero, Think chain) grade their cut samples as
    `truncated_no_answer`, not as extraction failures.
  - The stop path, run on a copy of the core run with a fake card value of 0.99 and a 1-prompt
    minimum:
    - the check exits 3;
    - `queue/stops.yaml` records the lineage and the reason;
    - the status shows it loudly;
    - every trajectory generate job, the copy job included, is held;
    - `unstop` releases them.
- **Bugs found on the way, all fixed before handover:**
  - The check report crashed on any cell with a card reference (pydantic objects in the
    JSON). The smoke model has none; the stop demo found it. It would have failed the first
    Olmo check on Colab.
  - `preview_inputs.py` ignored a model's `tasks:`.
  - With `--limit`, a subset's first prompts are not the full task's, so the first smoke
    attempt's copy job found nothing to copy. The smoke now drops subsets, and seeding checks
    per task that a reuse source holds every target prompt.
  - status.py ignored a queued job's `--limit`.

## 2026-12-20: The staged configs resolve and render (D-060; no new results)

- **Dry runs** (`python -m homog.generate --dry-run`, Hub reached for every SHA):
  - core: 48 shards per model.
  - rq3: 8 per checkpoint.
  - rq5: 24 per model.
  - replication: 18 per model and decoder, so 36 for the Olmo base.
- **The step branches still resolve to the 2026-11-28 snapshot** (section D): `step_100`
  b705ea628af0, `step_200` 71e18f5221e2, `step_300` aa8dffc0678e, `step_400` 2c2cf7cefa23.
  Branches can move. Every record stores its `resolved_sha`.
- **The step checkpoints render exactly like the final model** (`scripts/preview_inputs.py`):
  - same system prompt, chat template and stop token ids;
  - the same token budgets, with `<<<END OF INPUT>>>` at the same place.
  The rendered files differ only in their revision lines.
- **Replication inputs** render as in earlier previews.
  - Tulu: `<|user|>` turns, stop id 128001.
  - Think-SFT: its own Olmo system prompt (Q-008's caveat).
  - Olmo base and Llama base: the 3-shot format.
  - The longest base few-shot MATH-500 input on the 200 subset is 1,251 tokens, which leaves
    2,845 new tokens (Q-012's per-format budget).
- **Subsets nest on the real prompts.**
  - rq3 and rq5 have identical 100s.
  - Those 100 lie inside replication's MATH-500 200 and inside core.
  - The pilot's 40 lie inside the 100 on all four tasks.
- The four configs together are 48 queue jobs with distinct ids.

## 2026-12-20: Pilot results, Instruct-SFT vs Instruct (40 prompts per task, native, A100 40GB)

- **Source and scope.**
  - The report is `scripts/pilot_report.py --config configs/experiments/pilot.yaml`, from the
    author's Colab run (`<DRIVE_ROOT>/reports/pilot_report.txt`).
  - 5,120 samples, 3,840 verdicts and 320 metric records, all on one NVIDIA A100-SXM4-40GB.
  - Values are means over prompts, with 95% paired percentile bootstrap CIs over prompts. "lc"
    means length-controlled (D-051).
  - One seed, one decoder (native), and no correction for the ~30 comparisons.
  - SFT -> final bundles two transitions, DPO and RLVR.
- **The final model's outputs are less diverse on every task. The drop survives length control
  everywhere except MATH-500.**

  | Task | Vendi, SFT -> final | Difference [95% CI] | lc difference [95% CI] |
  |---|---|---|---|
  | HumanEval+ (40) | 1.80 -> 1.39 | -0.41 [-0.51, -0.31] | -0.41 [-0.50, -0.31] |
  | MBPP+ (39) | 1.98 -> 1.57 | -0.41 [-0.55, -0.27] | -0.45 [-0.57, -0.33] |
  | MATH-500 (40) | 1.71 -> 1.48 | -0.23 [-0.30, -0.16] | -0.05 [-0.15, 0.06] |
  | NoveltyBench (40) | 2.84 -> 2.11 | -0.73 [-0.93, -0.53] | -0.72 [-0.97, -0.41] |

  - NoveltyBench distinct classes (out of 16): 12.3 -> 9.0, -3.3 [-4.1, -2.55]; lc -3.2
    [-3.9, -2.25].
- **Among correct code, strategy clusters drop, but exact AST forms barely do.** The counts
  cover the prompts where both checkpoints have at least 2 correct samples: 33 HumanEval+, 28
  MBPP+ and 35 MATH-500.
  - Code clusters: HumanEval+ 3.46 -> 2.30, -1.15 [-1.79, -0.55]; MBPP+ 3.36 -> 2.57, -0.79
    [-1.43, -0.18]. Both hold under lc.
  - AST-distinct: HumanEval+ -0.64 [-2.12, 0.82]; MBPP+ -0.75 [-1.54, 0.11], lc -0.84
    [-1.58, -0.13].
  - So the final model's correct programs still differ in form but share approaches. The
    cluster thresholds are provisional (Q-013).
  - The final model has more correct samples per prompt (higher pass@1), so the drop is not an
    artifact of having fewer correct samples to count.
  - MATH-500 clusters: 1.43 -> 1.03, -0.40 [-0.69, -0.17], but lc -0.07 [-0.50, 0.46]. Math
    clustering is weak (kappa 0.29, 2026-12-18), so this carries no claim.
- **Quality: pass@1 rises on HumanEval+ and MATH-500; pass@16 shows no difference anywhere.**
  - pass@1: HumanEval+ +0.19 [0.11, 0.26]; MBPP+ +0.04 [-0.04, 0.11]; MATH-500 +0.13
    [0.07, 0.20].
  - pass@16: HumanEval+ +0.075 [0.000, 0.175]; MBPP+ 0.000 [-0.10, 0.10]; MATH-500 -0.05
    [-0.125, 0.000].
  - The MATH-500 pass@16 estimate points toward RQ2's crossover. But its CI reaches 0, and the
    2048-token cap counts against the final model (next bullet). 40 prompts cannot settle it.
- **The final model writes 1.3-2.4x more, and 18.8% of its MATH-500 samples hit the pilot's
  2048-token cap.**
  - Mean tokens, SFT -> final: HumanEval+ 204 -> 272, MBPP+ 115 -> 241, MATH-500
    380 -> 912, NoveltyBench 134 -> 227.
  - At the cap: 120/640 of the final model's MATH-500 samples (SFT: 2/640), and 7-12/640 on
    the other tasks at 1024.
  - So the MATH-500 lc estimates extrapolate: the two checkpoints' lengths barely overlap, and
    the final model's are censored at 2048. The lc cluster CI's lower end (0.945) sits below 1,
    the smallest possible count.
  - For Q-012: Olmo 3 Instruct's MATH-500 outputs often exceed 2,048 tokens, so option (a)
    (2,400 new tokens for every format) is out. Main keeps `max_new_tokens: null`, which is
    option (b).
  - D-045's 5% truncation flag fires on the pilot's MATH-500 cell for the final model. The
    pilot needs no rerun.
- **Token entropy does not track output diversity.**
  - Final minus SFT: HumanEval+ +0.032 [0.010, 0.057], higher while Vendi drops. MBPP+ -0.089
    [-0.119, -0.058]; MATH-500 +0.008 [-0.022, 0.038]; NoveltyBench -0.223 [-0.263, -0.187].
  - The entropy is top-20 renormalized and biased low (2026-12-01). It is a mean over tokens,
    so length also enters.
  - RQ3 must therefore track both; entropy is no proxy for diversity.
- **Throughput halves for long outputs.**
  - Every cell ran at 2,930-3,220 tokens/s except the final model on MATH-500, at 1,650.
  - This is consistent with Q-007: Olmo's KV cache (512 KiB per token) caps concurrency as
    sequences grow, and each shard's long tail runs nearly alone. The cause is UNVERIFIED; the
    KV-cache size vLLM logs would confirm it.
  - The projection pools rates per task over both checkpoints (1,894 tokens/s on MATH-500), so
    it underprices long-output checkpoints on math by about 15%.
- **Units.**
  - Logged: 2.14 units on the A100, at 5.4 units/h (UNVERIFIED rate). Generation including two
    model loads: 0.297 h (1.60 units). Verify: 0.038 h (0.20). Metrics: 0.061 h (0.33).
  - Setup and idle time are not logged. Load overhead is 3.2 min per model.
- **Projection for `configs/experiments/main.yaml`** (generation and loads, 90.8-218.5 M
  output tokens):
  - A100 40GB: 12.3-29.8 h = 66.4-160.8 units (measured rates).
  - L4: 30.9-152.3 h = 52.9-260.5 units. These are spec-scaled (x0.19-0.39 of the A100), and
    Q-007 makes the costly end likelier for Olmo.
  - MATH-500 is 77-84% of every cell's cost.
  - Seven of the nine checkpoints are unmeasured. Their lengths range from Instruct-SFT's to
    Instruct's at the full budget, which is a guess, not a bound.
  - CPU stages at the A100 VM's speed: verify ~2.9 h, metrics ~3.9 h. That is ~37 units if
    they run in an A100 session.
- The budget plan is D-059 (PROPOSED).

## 2026-12-18: Colab driver, job queue and pilot configs (D-055 to D-058; no study results yet)

- **The queue works end to end with the real stage CLIs (CPU smoke).**
  - Setup: a scratch copy of the smoke outputs, `seed` then `run --resource cpu`. Generate and
    verify ran as subprocess jobs and were no-ops, since their shards were complete. They
    were marked done with their logs on disk.
  - Kill test: with the NoveltyBench metric shards deleted, the whole runner process group was
    SIGKILLed 6 s into the metrics job. The job stayed in todo, and its lease was left behind
    with a dead pid on the same host. `status` showed it as runnable at once.
  - Resume: the next `run` took the job over, wrote the 4 missing units, released the lease and
    marked it done. All 32 metric records were back.
  - `--require-complete` exits 3 when a unit's verdicts are deleted.
- **Pilot and main resolve against the pinned SHAs** (`--dry-run`). The pilot is 8 shards and
  5,120 samples. Main is 48 shards per model, 432 in all, and 326,304 samples.
  `scripts/preview_inputs.py` renders the pilot's chat inputs with max_tokens 1024, and 2048
  for math. The longest inputs are 470 (HumanEval+), 211 (MBPP+), 317 (MATH-500) and 85
  (NoveltyBench) tokens.
- **The Tulu 3 cards give no inference settings** (Hub, at the pinned SHAs). The final card's
  "Generation Temperature: 1.0" sits under "PPO settings for RLVR". Every
  `generation_config.json` has T 0.6 / top_p 0.9. Deployed stays 0.6 / 0.95 for Tulu (D-025,
  D-057).
- **Specs alone cannot say whether an L4 or an A100 is cheaper per token.** NVIDIA's L4 page
  and the A100 datasheet, checked 2026-12-18:
  - L4: 121 dense bf16 TFLOPS (242 with sparsity), 300 GB/s.
  - A100 40GB SXM4: 312 TFLOPS (624 with sparsity), 1,555 GB/s.
  - The A100's speedup is bounded by 2.58x (compute) and 5.18x (bandwidth). Its unit rate is
    3.16x the L4's (5.4 vs 1.71 units/h; the author's rates, UNVERIFIED against Colab). The
    pilot measures only the GPU it runs on.
- Pending: the pilot run on Colab and its report, which answers whether SFT vs RLVR shows on
  40 prompts and gives the projected units against the 100-unit budget.

## 2026-12-18: diversity metrics (D-046 to D-053) on hand-written sets and the CPU smoke run (no study results yet)

- **Raw-code embeddings do not separate strategies; normalized code does.** On the 86
  hand-written code pairs (`scripts/calibrate_strategy_thresholds.py`, UniXcoder):
  - Raw source: same-strategy distances 0.12-0.36, different 0.075-0.55. No threshold beats
    labelling every pair "different" (accuracy 0.84). Comments, names and docstrings dominate
    the embedding.
  - After AST normalization: same-strategy median 0.015. At the chosen 0.08, accuracy 0.93,
    kappa 0.73, with 10/14 same-strategy pairs merged and 70/72 different pairs kept apart.
  - The AST hash is strict: it merges only 4/14 same-strategy pairs. The other 10 differ in
    small structure: `total += i` against `acc = acc + k`, swapped operands
    (`n + f(n - 1)` against `f(m - 1) + m`), or an intermediate variable before `return`. It
    never merges different strategies (72/72).
- **Math strategy clustering is weak.** On 42 hand-written pairs (GTE, answer removed),
  same-method paraphrases span 0.137-0.341 and different methods start at 0.146. The best
  threshold reaches accuracy 0.81, against 0.76 for labelling every pair different; at 0.16,
  kappa is 0.29. The math strategy metric should not carry a claim before Q-013's annotation.
- **The NoveltyBench v1.0 classifier is reproduced exactly, and is fragile on short texts.**
  - Ids match sentencepiece, and our scores match the reference per-pair code to 1e-7.
  - "The cat sat on the mat." against "Stock markets fell sharply on Tuesday." scores 0.105,
    just above the 0.102 threshold. Partitioning that pair, a paraphrase of the first and a
    duplicate therefore gives one class. The paraphrase pair scores 0.588; two unrelated
    multi-line texts score 0.083.
  - The classifier was trained on full generations, and one-line inputs are out of
    distribution. How it behaves on real NoveltyBench responses, which are mostly longer, is
    UNVERIFIED until the first real run.
- **On the smoke run** (Qwen2.5-0.5B, 2 prompts per task, 4 samples, 2 formats x 2 decoders,
  `outputs/verify_v1`):
  - The stage computed all 16 units in 25.7 s on the laptop CPU, models included. A re-run
    is a no-op (0.7 s, no embedding computed). The cache is 408 KB.
  - Strategy metrics are almost all undefined: only one cell-prompt has c >= 2 (chat, native,
    MATH-500 `test/algebra/2232.json`: 2 correct, 1 cluster). The report shows every strategy
    row as n/a (0 paired prompts), which is the intended behaviour.
  - The length-control slope cannot be fit here (2 prompts x 2 cells = 0 residual df). The
    first build printed a "length-controlled" Vendi of -2.1, which led to the
    `min_length_df` guard (D-051).
  - Example values (not results, given the model and the 2 prompts): NoveltyBench native
    distinct-classes is 4 of 4 in both formats; Self-BLEU is 0.045 for base_fewshot against
    0.122 for chat.
- **Pre-existing environment conflict, found while pinning the metric dependencies (fixed
  2026-12-18 by D-054).** The committed `requirements-colab.txt` did not resolve:
  `numpy==2.4.6` (requirements-verify.txt) against vllm 0.34.0 -> mistral-common 1.13.x ->
  `numpy<2.4` (`uv pip compile`, Python 3.11 and 3.12, linux x86_64).
  `notebooks/colab_generate.ipynb`'s `pip install -r requirements-colab.txt` would therefore
  have failed. The new metric pins resolve with vllm once numpy is relaxed to `<2.4` (numpy
  2.3.5 selected).
  - **Fix.** numpy is now pinned to 2.3.5. The Colab file compiles for 3.11 and 3.12, and
    `requirements.txt` compiles on macOS. The local tests pass on 2.3.5.
  - **Unchanged outputs.** Bootstrap draws, pass@k CIs and entropy arrays are bit-identical
    under 2.4.6 and 2.3.5. Sampling never goes through numpy.
  - **Still to check on Colab.** The wheels-only compile needs glibc >= 2.31 (llguidance's
    wheel). Whether Colab's image meets this is UNVERIFIED until the first Colab run.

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
