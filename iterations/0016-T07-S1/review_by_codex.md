A is the better basis for testing C-0038, the hypothesis that at least 10% of uniformly sampled, memory-feasible Qwen3-8B configurations match or beat the knapsack baseline on fresh six-task items at each of two memory budgets. A samples the population named in the claim and distinguishes finding a winner from estimating how common winners are. [INFER] B’s proposed archive analysis cannot identify uniform winner prevalence, even with perfectly measured scores for the five archived configurations. [INFER] The main uncertainty for A is whether a sufficiently informative item panel fits the 64 GPU-hour cap. [OBS:candidates/A.md]

## Candidate A

**Fatal flaws.** None identified in the fixed-panel experiment. With equal inclusion probabilities and a frozen scoring rule, the winner count supports inference about the feasible population **on those panel items**. A correctly qualifies what that count can establish about new items or about why the historical five lost. [INFER]

**Evidence problems.** The charter supports the reported best-of-five deficits of 1.01 and 0.92 macro-score points at 5.155 and 5.762 GiB, respectively. They are historical eight-family comparisons, and A keeps them distinct from the proposed six-task measurement. [OBS:CHARTER.md] A nevertheless omits G-0091, the shelved archive-witness and tail-extrapolation proposal. That record matters because its roughly 300 A100 GPU-hour estimate applied to an archive design with no observed uniform winner count. A should explain how sampling deployed configurations on a fresh panel answers a different question and which cost assumption now needs testing. [OBS:knowledge/graveyard.jsonl]

**Fixable weaknesses.**

- Freeze the sampling frame explicitly. “Existing equal-memory eligibility rule” leaves open whether all configurations under the hard cap qualify or only those in a band near it. Both rules can yield uniform draws, but their winner fractions can differ. State the byte predicate, how equivalent deployments are counted once, and how equal inclusion probabilities are obtained. [INFER]
- Preregister an item-precision check alongside the timing check. The allowance of about 1.03 GPU-hours per arm-panel run is the cap divided across 62 runs, not a measured runtime. Having enough clusters to compute an interval may still leave nearly every configuration’s sign unresolved. Also specify which observed token or logit pattern would qualify the score-based interpretation, as the project directives request. [OBS:candidates/A.md] [OBS:process/directives.md]
- Specify the decision for zero winners **at both budgets**. A correctly guards against choosing one empty budget after seeing both counts. A separately preregistered rule requiring both counts to be zero can reject the joint “at least 10% at each” hypothesis without claiming simultaneous upper bounds below 10% for each budget. Under the large-population approximation and independent configuration draws, that joint event has probability at most \(0.9^{60}\) on the fixed panel. State which conclusion the experiment will record. [INFER]

**Unique value.** A tests its sampler on an enumerable space where early choices have unequal numbers of feasible completions. That check can catch a sampler that chooses each local option uniformly while oversampling some complete configurations. Its joint resampling of source/query clusters also preserves the common knapsack comparison across all draws. Both details should survive synthesis. [INFER]

**Clarity.** Define a “panel winner” at first use as a configuration whose equally weighted mean paired difference across the six tasks is at least zero on the frozen items. Label the probability calculations as conditional on that fixed-panel prevalence. This makes clear why a configuration can count as a tie while its expected difference on new items remains uncertain. [INFER]

## Candidate B

**Fatal flaws.**

- B’s top proposal treats a normal-tail calculation from five calibration-selected arms as an upper bound on uniform winner prevalence. A higher selected mean would establish neither a normal score distribution nor an ordering of the selected and uniform upper tails. For example, calibration could select five similar near-misses while systematically overlooking a family of winners. The archive cannot rule out that possibility, so a large standardized gap cannot refute C-0038. The same conversion from standardized gap to prevalence invalidates the decisive rule in B’s uniform pilot, even though the pilot’s actual winner count is informative. [INFER]
- B’s fresh-item comparison changes two things together. It compares the knapsack’s lead over `s0le`, the calibration-selected search pick, on fresh **six-task** items with its archived **eight-family** lead. A smaller gap could result solely from task weighting. Moreover, even a genuine reversal for this one search pick would leave the uniform winner fraction unknown. Neither outcome licenses rewriting C-0038 as an item-noise claim. [INFER]

**Evidence problems.** G-0091 records the roughly 1% figure as a forecast for an archive test that was never run. B identifies it as a forecast initially, but then uses it to characterize a different sampling population. Its one-grid-step lower memory cutoff changes that population again. The project record supplies no measured prevalence for either population. [OBS:knowledge/graveyard.jsonl] [OBS:context/codex_rounds/R15_review_by_codex.md] B also understates the pilot’s chance of missing all winners. At exactly 10% prevalence, six independent draws miss with probability \(0.9^6=53.1\%\); 46.9% is the probability of finding at least one. These are inference errors, with no indication of fabricated citations. [INFER]

**Fixable weaknesses.** Independent item halves need not give identical estimated effects for the same configuration. Use identical duplicated outputs for an exact-zero check and use repeated splits to measure variability. [INFER] B’s 56 A100 GPU-hour ceiling also needs a stopping rule. Reducing the pilot to four draws and two comparators per budget still requires 12 runs, so a measured cost above \(56/12\) GPU-hours per run already exceeds that allowance before overhead. [INFER] Finally, the proposed random-effects decomposition needs reconciliation with the project’s explicit restriction on decomposition analyses. [OBS:process/directives.md]

**Unique value.** B proposes replaying the knapsack on archived inputs and checking generated tokens against stored outputs. That could expose scoring or decoding drift before a fresh-panel comparison. Including `s0le` on the same fresh items could also answer a separate reproducibility question at known incremental cost, provided its historical reference is recomputed with the same six-task weights. [INFER]

**Clarity.** B’s prediction tables present item noise as a rival to both common and rare winners. Either prevalence can coexist with noisy scores. Separate the population question, “How many configurations win?”, from the measurement question, “How often would their ranking change on fresh items?” Define the standardized gap in words and label its normal-tail interpretation as assumption-dependent. [INFER]

## Head-to-head judgment

Prefer A. Its uniform draws and paired scores measure the quantity the ledger asks about, and an inconclusive result has a clear interpretation. [INFER] Retain B’s archived-token replay check. The cheapest next step is to time A’s six-task panel and establish whether it can resolve paired differences within the cap before committing to 30 draws per budget. [INFER]

```verdict
preferred: A
fatal:
  A: []
  B:
    - "Standardized score gaps do not identify or bound uniform winner prevalence."
    - "Changing task weights and items together prevents attribution of a smaller historical gap to item noise."
fabrication_suspected:
  A: []
  B: []
```