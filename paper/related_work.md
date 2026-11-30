# Related work scan (2026-11-28)

**Verification.** Every entry below was checked against the arXiv API on 2026-11-28 (id, title,
authors, dates, comments) and its abstract was read. Summaries are paraphrases of the abstract,
unless marked *(full text)*, meaning the claim was checked in the arXiv HTML. Venue is given only
when the arXiv record states it. Entries the scan found but did not open are listed at the end as
UNVERIFIED and must not be cited until opened.

## Positioning: RQ1 has already been done on our primary lineage

**Karouzos, Tan & Aletras (2026), arXiv 2604.16027** traces output diversity through three Olmo 3
7B lineages: Think, Instruct, and RL-Zero. It covers 13 checkpoints, 15 tasks and four diversity
metrics, with K = 16 samples at T 0.6 / top_p 0.95 *(full text, Sec. 3)*. It reports stage-wise
loss as a share of base diversity. Instruct loses 38% at SFT, 23% at DPO and 5% at RL; Think
loses 62%, 4% and gains 4%; RL-Zero retains 93% *(full text, Table 1, SBERT, 15-task average)*.
It also splits diversity loss on six verifiable tasks into removal of incorrect outputs versus
narrowing among correct outputs. That is our RQ1 on our primary lineage, plus RQ4 and a large
part of RQ2.

What it does **not** do (checked in the full text):
- **Decoding:** no min-p, and no per-stage temperature sweep. Appendix H compares only base
  models at T 1.0 / top_p 0.7 vs T 0.6 / top_p 0.95. The abstract nevertheless concludes that
  collapse "cannot be addressed at inference time alone".
- **RL dynamics:** no intermediate RL `step_` checkpoints.
- **Other lineages:** no Tulu 3. Tulu is cited only for decontamination.
- **Benchmarks:** no HumanEval+ / MBPP+, no MATH-500 (they use MATH-Algebra and -Geometry), and
  no NoveltyBench.
- **Crossover:** pass@16 is reported, but no pass@k crossover against the parent checkpoint.

It also notes a fact we had wrong: Olmo 3 Instruct-SFT is initialized from Think-SFT, not from the
base model (confirmed in the Olmo 3 report, see D-029 in DECISIONS.md).

On Tulu 3, the stage-wise picture is also partly covered: Shypula et al. (code and creative
writing), Fortier et al. (open-ended, stages after the base) and Parikh (one-word answers) all
use the Tulu 3 8B stage checkpoints.

**Decision (2026-11-28, DECISIONS.md D-031):** the paper is reframed around the gaps in the last
section. RQ3, RQ5 and RQ2 are the contributions. RQ1 is presented as a replication on Olmo 3
Instruct (with the Think-SFT warm start as its own stage) and Tulu 3 under one protocol, and
Karouzos et al. are cited up front as the source of the Olmo 3 stage-wise result.

## Entries

### Direct overlap: stage-wise diversity on Olmo 3 / Tulu 3 checkpoints

1. **Karouzos, Tan & Aletras (2026). Where does output diversity collapse in post-training?**
   arXiv preprint. https://arxiv.org/abs/2604.16027
   - Summary: Traces diversity through the Olmo 3 Think, Instruct and RL-Zero lineages. Finds that
     where collapse happens depends on data composition (Think collapses at SFT; DPO matters more
     in Instruct). Removing chain-of-thought leaves answer diversity unchanged. Splits loss on
     verifiable tasks into a quality-filter part and real narrowing among correct outputs.
   - How we differ: we are **not** different on RQ1 or RQ4 for Olmo 3 Instruct. Our remaining
     contributions are RQ3 (step checkpoints), RQ5 (per-stage decoder recovery including min-p),
     RQ2's link to a statistically tested pass@k crossover, stronger tests (EvalPlus, MATH-500),
     NoveltyBench, and the same protocol run on Tulu 3.

2. **Shypula et al. (2025). Evaluating the Diversity and Quality of LLM Generated Content.**
   COLM 2025 (per arXiv comment). https://arxiv.org/abs/2504.12522
   - Summary: Introduces "effective semantic diversity", meaning diversity among outputs that
     pass a quality threshold. Preference-tuned models show lower raw diversity but higher
     effective semantic diversity than SFT or base models. *(full text, Table 1)* The models
     include Llama-3.1-8B -> Tulu-3-8B-SFT -> -DPO -> Tulu-3-8B (PPO), Tulu-3.1-8B (GRPO), plus
     Tulu 2 and Llama-3.1 70B families.
   - How we differ: prior art for our Tulu arm and RQ2. Their quality-conditioned result points
     the opposite way from Karouzos et al.'s raw-diversity story; we would measure both under one
     protocol, with executed EvalPlus tests and counted solution strategies.

3. **Fortier, Chen & West (2026). Is Convergence Inevitable? Tracing Output Homogeneity Back to
   Base Models.** arXiv preprint (v3, 2026-11-12). https://arxiv.org/abs/2608.11426
   - Summary: Semantic convergence already appears at the first alignment stage (SFT). Controlled
     SFT runs show that data can reveal and amplify convergence but not introduce it, and base
     models can be prompted into instruct-like collapse. *(full text)* Stage comparison uses
     Tulu 3 8B/70B and Olmo 3 7B/32B at SFT, DPO and final; base models are left out of that
     comparison because of prompting confounds.
   - How we differ: they cover open-ended prompts only, and their stage comparison excludes
     base. We include base, with an explicit prompt-format control (Q-002), and add the code and
     math domains.

4. **Parikh (2026). The One-Word Census: Answer-Choice Conformity Across 105 Language Models.**
   arXiv preprint. https://arxiv.org/abs/2607.12796
   - Summary: Asks 105 models to name one item from a category ("Name a tree") and measures
     convergence on the same answers. Heavily post-trained assistants are the most conformist.
     *(full text, Table 1)* Olmo 3 7B, Olmo 3.1 32B and Tulu 3 8B sampled at base/SFT/DPO/RL:
     "SFT does most of the work".
   - How we differ: one narrow task type (single-word answers). We study multi-token code, math
     and open-ended outputs, and correctness-conditioned diversity.

5. **Li et al. (2026). Narrative Flattening: How Post-Training Compresses Thematic, Affective, and
   Stylistic Variation in LLM Fiction.** EMNLP 2026 Main (per arXiv comment).
   https://arxiv.org/abs/2605.27878
   - Summary: Compares story continuations from four OLMo 32B checkpoints (Base, SFT, DPO, RLVR)
     against human text. Post-training makes thematic motion, emotional intensity and linguistic
     variation more uniform.
   - How we differ: fiction only, at 32B; we cover verifiable domains at 7-8B, and decoding.

6. **Qiu et al. (2026). Revisiting LLM Homogeneity Through a Multidimensional Lens.** arXiv
   preprint. https://arxiv.org/abs/2611.01549
   - Summary: Measures homogeneity with 25 interpretable metrics across five dimensions on 18
     LLMs. Finds models share global semantics but differ in lexical, structural and
     interactional form, and embedding similarity tracks human similarity judgments poorly.
   - How we differ: they compare models with each other; we measure diversity within one
     model's samples across training stages. Relevant to metric choice.

### Seed papers

7. **Kirk et al. (2024). Understanding the Effects of RLHF on LLM Generalisation and Diversity.**
   https://arxiv.org/abs/2310.06452
   - Summary: Compares SFT, reward modelling and RLHF stages on summarization and instruction
     following. RLHF generalizes better out of distribution than SFT but substantially reduces
     output diversity, a trade-off between the two.
   - How we differ: they train their own pipeline on two tasks; we attribute diversity loss
     across the released stages (including DPO and RLVR) of full open pipelines, in three domains.

8. **Yue et al. (2025). Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs
   Beyond the Base Model?** NeurIPS 2025 Oral (per arXiv journal ref).
   https://arxiv.org/abs/2504.13837
   - Summary: Using pass@k at large k, finds that RLVR models win at small k but base models
     overtake them at large k. RLVR mostly sharpens toward solutions the base already samples,
     rather than adding new ones.
   - How we differ: we test whether fewer distinct correct strategies predict the crossover, per
     transition and against the immediate parent (not only the base).

9. **Zhang et al. (2025). NoveltyBench: Evaluating Language Models for Humanlike Diversity.**
   https://arxiv.org/abs/2504.05228
   - Summary: A benchmark of curated prompts and filtered real user queries that measures
     whether a model produces multiple distinct, high-quality outputs. Across 20 models, it finds
     far less diversity than human writers, and larger models in a family are often less diverse.
   - How we differ: we use it as our open-ended domain and track it across stages and decoders.
     Its official protocol (10 samples, 2048 tokens) differs from ours (D-020, Q-004).

10. **Jiang et al. (2025). Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and
    Beyond).** NeurIPS 2025 D&B Oral (per arXiv comment). https://arxiv.org/abs/2510.22954
    - Summary: Introduces Infinity-Chat, a large set of real open-ended queries. Documents
      repetition within models and homogeneity across many LMs, plus miscalibration of reward
      models and LM judges on such prompts.
    - How we differ: they compare released models with each other; we localize loss to training
      stages within one lineage.

11. **Shaib et al. (2024). Standardizing the Measurement of Text Diversity: A Tool and a
    Comparative Analysis of Scores.** AACL 2025 (per arXiv comment).
    https://arxiv.org/abs/2403.00553
    - Summary: Tests how well existing diversity scores agree and releases the `diversity`
      package. Fast compression ratios track slow n-gram homogeneity scores. Reporting four
      scores with low mutual correlation is enough: compression ratios, self-repetition of long
      n-grams, Self-BLEU and BERTScore.
    - How we differ: a methods source; we will adopt their recommended lexical scores so our
      numbers are comparable.

12. **West & Potts (2025). Base Models Beat Aligned Models at Randomness and Creativity.**
    https://arxiv.org/abs/2505.00047
    - Summary: On random number generation, mixed-strategy games and creative writing, base
      models outperform their aligned versions, which suggests alignment trades these abilities
      away.
    - How we differ: they compare base with aligned; we place the loss at a specific stage and
      ask how much decoding recovers.

### RL-specific diversity, pass@k and entropy (RQ2-RQ4)

13. **Yang (2026). When Pass@k Crossovers Are Real - and Why: Paired Inference and the Markov
    Kernel of RLVR.** arXiv preprint (v3). https://arxiv.org/abs/2609.22547
    - Summary: Because pass@k estimates reuse samples, pointwise error bars cannot establish a
      crossover; proposes a paired prompt-level bootstrap test. Among nine public RLVR
      checkpoints only one narrowly passes, and asymmetric truncation can create, hide or reverse
      crossovers.
    - How we differ: we should **adopt** this test for RQ2. Its truncation warning bears directly
      on our 4096-token cap (Q-001).

14. **Zhou & Li (2026). Locked at the Entrance, Open Inside: Where RLVR Narrows the Solution
    Space.** arXiv preprint. https://arxiv.org/abs/2608.29188
    - Summary: On Countdown (enumerable solution families), RLVR cuts solution coverage by up to
      67%, mostly at the first step of the solution. *(full text)* Also reports that the Olmo 3
      SFT -> DPO -> RLVR ladder raises pass@1 while preserving early-step entropy.
    - How we differ: controlled toy task with their own PPO/GRPO runs; we measure strategy counts
      on real code/math benchmarks across released checkpoints.

15. **Bansal et al. (2026). RL Excursions during Pre-Training: Re-examining Policy Optimization
    for LLM training.** arXiv preprint. https://arxiv.org/abs/2606.04272
    - Summary: Applies RL, SFT and SFT->RL to intermediate pre-training checkpoints of a model
      trained from scratch. RL from base expands the output distribution; the sharpening reported
      elsewhere appears only when RL follows SFT.
    - How we differ: direct evidence for RQ4 from their own models; we test it on released Olmo 3
      RL-Zero vs Instruct checkpoints.

16. **Cui et al. (2025). The Entropy Mechanism of Reinforcement Learning for Reasoning Language
    Models.** https://arxiv.org/abs/2505.22617
    - Summary: Policy entropy collapses early in RL for reasoning, and performance trades off
      against entropy along a fitted law, R = -a*e^H + b. Proposes entropy-management methods.
    - How we differ: they study their own training runs; RQ3 measures token entropy and output
      diversity on Ai2's released RL checkpoints.

17. **Choraria et al. (2026). Know Thy Reasoner: Not All Language Models Explore Alike.** arXiv
    preprint, extending an ICLR 2026 workshop paper. https://arxiv.org/abs/2604.10827
    - Summary: Argues the best test-time compute strategy (breadth vs depth) depends on a model's
      "diversity profile". Low-diversity aligned models gain from refinement; high-diversity base
      models need breadth.
    - How we differ: a downstream use of diversity profiles; we measure how those profiles change
      across stages.

### Code-strategy diversity and alignment-induced narrowing (RQ2)

18. **Lee et al. (2025). How Diversely Can Language Models Solve Problems? Exploring the
    Algorithmic Diversity of Model-Generated Code.** https://arxiv.org/abs/2503.00691
    - Summary: Proposes metrics that cluster generated code solutions with an LM to count distinct
      algorithms, and compares model-generated with human-written solutions.
    - How we differ: a candidate method for our strategy counting; they don't study training
      stages.

19. **Wu, Black & Chandrasekaran (2024). Generative Monoculture in Large Language Models.**
    https://arxiv.org/abs/2407.02209
    - Summary: Defines "generative monoculture", output diversity narrower than the training data
      supports, shown on book reviews and code generation. Simple decoding countermeasures do not
      fix it.
    - How we differ: they show the effect exists; we locate which stage causes it and measure what
      decoding recovers.

20. **Murthy, Ullman & Hu (2025). One fish, two fish, but not the whole sea: Alignment reduces
    language models' conceptual diversity.** NAACL 2025 (per arXiv journal ref).
    https://arxiv.org/abs/2411.04427
    - Summary: Relates within-"individual" variability to population-level variability in
      simulated LLM populations. Aligned models show less conceptual diversity than their
      instruction-tuned counterparts, and none reach human diversity.
    - How we differ: conceptual diversity for social-science simulation; we use task outputs and
      stage-level attribution.

### Decoding and mitigation (RQ5)

21. **Nguyen et al. (2025). Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM
    Outputs.** ICLR 2025 Oral (per arXiv journal ref). https://arxiv.org/abs/2407.01082
    - Summary: Min-p truncation scales its threshold with the top token's probability, which
      keeps coherence at high temperature and improves the quality-diversity balance over top-p.
    - How we differ: we use min-p as one decoder in RQ5, applied at each training stage.

22. **Zhang et al. (2025). Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM
    Diversity.** https://arxiv.org/abs/2510.01171
    - Summary: Attributes mode collapse partly to typicality bias in preference data, and shows
      that prompting a model to verbalize a distribution over responses restores diversity
      without training.
    - How we differ: a prompting mitigation; we measure decoder-only recovery and could cite it as
      evidence that the narrowing comes from preference data (DPO).

23. **Khoriaty, Williams-King & Feng (2026). "I've Seen How This Goes": Characterizing Diversity
    via Progressive Conditional Surprise.** ICML 2026 workshop paper (per arXiv comment).
    https://arxiv.org/abs/2606.01811
    - Summary: A diversity metric read from a base model's in-context log-probabilities over a set
      of samples, with no embedding model or reference corpus.
    - How we differ: a candidate metric. Its stage-wise OLMo-2 findings came from the sweep and
      are not verified by me.

## UNVERIFIED (seen in the scan, not opened; do not cite yet)

- ModeBench (arXiv 2610.11064), approach-level math diversity (2606.29985), JPlag redundancy in
  RLVR code (2605.28022), "No Free Lunch in RLVR" (2610.39295), pass@k inversion (2607.20543),
  Reasoning Boundary Paradox (2510.02230), Invisible Leash (2507.14843), diversity collapse as
  overtraining (2606.15455), catastrophic strategy collapse (2610.02835), SFT overtraining and
  entropy collapse (2606.18487), layer merging and diversity (2610.22999), temperature fragility
  (2609.15476), selective layer restoration (2602.06665), calibration bottleneck (2605.11128),
  The Alignment Tax (2603.24124), annotations mitigate mode collapse (2605.09995),
  Rios-Sialer position paper (2601.06116), Wright et al. epistemic diversity (2510.04226),
  "Revisiting Entropy in RL for Large Reasoning Models" (Findings of ACL 2026).
- The claim that NoveltyBench itself reports the largest drop at DPO for OLMo 2 stages: not
  checked against the paper.

## Gaps this paper targets (adopted 2026-11-28, D-031)

1. **RQ3: RL dynamics on released checkpoints.** Diversity and token entropy across
   `step_050` .. `step_400` + final (step 450) of Olmo-3-7B-Instruct. The RL-Zero repos carry
   19-33 step branches each, so the same analysis extends to RL-Zero. None of the verified papers
   uses these checkpoints.
2. **RQ5: per-stage decoder recovery.** Temperature x min-p curves with quality cost at every
   stage. This directly tests Karouzos et al.'s claim that collapse cannot be fixed at inference
   time, which they checked only on base models.
3. **RQ2: correct-answer strategies -> certified crossover.** Count distinct correct strategies
   (EvalPlus-verified code, MATH-500) and test whether the loss predicts a crossover against the
   parent, using Yang's paired test.
4. **One protocol across lineages.** Prior results disagree on which stage dominates: SFT
   (Parikh; Fortier et al.), DPO for Instruct (Karouzos et al.), or preference tuning raising
   diversity among valid outputs (Shypula et al.). One protocol on Olmo 3 Instruct (with the
   Think-SFT warm start made explicit) and Tulu 3 could reconcile them.
