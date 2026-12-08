## Candidate A

**Fatal flaws in the stated conclusions**

- **P1 does not establish that the charter’s success test is out of reach.** [OBS:context/codex_rounds/R9_codex.md] The 0.183-point standard error describes a fixed comparison pooled across budgets. R9 explicitly says a future selector needs its own paired variance estimate. The +0.86 is a held-out gain over `s0le` on one historical panel that included knapsack. [INFER] Neither quantity bounds the gain of a fresh candidate over knapsack and grid. An effect size giving 80% power is also not a minimum observed lead required to pass. The reported 1.1–1.2 points can serve as a planning scenario, but the proposed rule “MDE > 0.86” cannot establish that the verdict needs resizing.
- **P2 cannot identify a limit on allocation search from seed variation in `s0le` alone.** [OBS:candidates/A.md] The proposed full-verdict comparison varies the AWQ draw at one 5.762 GiB allocation. [INFER] Even large seed effects could move every allocation’s score together and preserve their ordering. A seed-by-allocation comparison on independent intact configurations would distinguish that case from actual rank reversals. The narrower question about reproducibility at fixed allocation survives.
- **P3 and P4 infer impossibility from observations compatible with a working procedure.** [INFER] Balanced wins and losses against FP16 describe one configuration’s net accuracy. A fidelity measure could still order several configurations correctly. Likewise, a single frozen procedure can evaluate each deployment length and select different configurations at 16K and 32K. Rank reversals would establish a limitation of reusing a 16K ranking. [OBS:CHARTER.md] The charter requires a common procedure across lengths.

**Evidence problems**

- [FACT:arXiv:2407.09141] A misattributes a Gaussian **weight**-noise experiment to *Accuracy is Not All You Need*. The paper documents correctness flips under compression, but its Gaussian intervention perturbs output log probabilities. [FACT:arXiv:2608.15046] *Certifying Compressed Language Models: An Audit and a Statistical Toolkit* does report calibration-draw reversals in five of eight cells. Its fivefold churn statistic comes from a separate cross-model analysis. These are attribution errors involving identifiable papers. [Accuracy is Not All You Need](https://arxiv.org/html/2407.09141v1) · [Certifying Compressed Language Models: An Audit and a Statistical Toolkit](https://arxiv.org/abs/2608.15046)
- [OBS:context/PROJECT_recent.md] The project reused a full-size LongBench evaluation. That establishes prior exposure of those items. It does not inventory all eligible fresh items. [OBS:candidates/A.md] The cited AWQ source file and the filesystem searched for FP16 outputs are also outside the supplied bundle. The seed/cache claim and archive search therefore remain unverified here.
- [OBS:knowledge/claims.jsonl] At 4.548 GiB, failure types differ sharply by task and arm. [INFER] P6’s one-budget output counts and Llama macro losses do not locate a common collapse threshold near 4.7 GiB. A teacher-forced score can also predict a free-running failure, as the archived JSON suffix-copy result illustrates.

**Fixable weaknesses.** [INFER] Recompute joint power by resampling each prompt with all budgets and comparators together. The reported 18% false-loss probability assumes independent budget tests despite shared prompts. For P4, check deployed memory at each length before interpreting rank changes, and include a measurement beyond 32K to test a claim about crossing Qwen3’s stated boundary. For P5, archive replay can establish late allocation movement. Attributing that movement to scoring noise also requires repeat scores for the same incumbents.

**Unique value.** [INFER] Retain A’s zero-GPU audit of prompt freshness and contrast-specific precision. It can clarify what a future positive or null verdict would resolve. Retain calibration-draw sensitivity as a distinct reproducibility question, with seed effects paired across independent allocations.

## Candidate B

**Fatal flaws.** [INFER] None in the two problem statements. A constant class-pair log-odds shift preserves the ordering of questions within that pair, giving the TREC question a falsifiable prediction. The RAG question likewise survives either outcome of a blinded review of answer identity.

**Evidence problems.** [OBS:knowledge/claims.jsonl] The full R17 record supports the same-class excess and the falsifier for answer-name preference. The quoted 0.789 and 0.680 accuracies are specifically for identity numbering. B should report paired accuracy under the renamings before using the size of the coarse-task gain across mappings. [OBS:context/codex_rounds/R18_review_by_codex.md] At 5.762 GiB the RAG result was 22 knapsack-only successes versus 15 `s0le`-only successes in 800 items, with exact paired \(p=.324\). That count belongs beside the task means because it sets the precision of any mechanism claim.

**Fixable weaknesses**

- [OBS:context/codex_rounds/R17_review_by_codex.md] The initial design requested all legal-label probabilities, but the reviewed minimum probe required only terminated old-name and mapped-name odds. Verify that every required coarse-class pair was scored on the common prompts before assigning the analysis zero GPU-hours. [INFER] Compute ordering within each renaming before averaging. A pooled ordering can change through map-specific offsets alone. A stable average can also hide opposing class-pair changes.
- [FACT:arXiv:2102.09690] *Calibrate Before Use: Improving Few-Shot Performance of Language Models* directly studies prompt-induced answer preferences and is a closer precedent for B’s offset explanation than generic compression-flip counts. [INFER] The open question is whether compression changes class discrimination under a shared prompt and mapping. [Calibrate Before Use: Improving Few-Shot Performance of Language Models](https://arxiv.org/abs/2102.09690)
- [INFER] For RAG, audit every pair of *different generated answers*, including pairs tied under the substring scorer. Two outputs can both receive zero even when one expresses an unlisted correct alias. Counting those items only in the denominator could miss a change in the adjudicated winner. The proposed teacher-forced odds can then characterize competition between the two observed answers, conditional on those answers having been generated. [FACT:arXiv:2109.05289] *What's in a Name? Answer Equivalence For Open-Domain Question Answering* documents this alias-coverage problem. [Paper](https://arxiv.org/abs/2109.05289)

**Unique value.** [INFER] B contributes two checks with distinct interpretations. Within-map class-pair ordering can rule out a pure class offset on TREC. Blinded entity adjudication can determine whether the RAG scorer credited the factual answer each model actually gave, before spending GPU time on paired continuations.

## Head-to-head

[INFER] **Prefer B.** Its TREC question advances the completed renaming experiment with a test that can distinguish two explanations for the same accuracy gain. Its RAG audit can resolve a scoring ambiguity on stored outputs. Carry A’s fresh-item and power audit into synthesis as trial planning. Feasibility on a fresh independent configuration pool remains open for both candidates. [OBS:knowledge/claims.jsonl]

```verdict
preferred: B
fatal:
  A:
    - "P1 treats historical panel headroom and a planning MDE as feasibility bounds."
    - "P2 cannot infer allocation-rank instability from seed variation in one allocation."
    - "P3 and P4 infer universal limits from flip balance and length-dependent rankings."
  B: []
fabrication_suspected:
  A: []
  B: []
```