Candidate A is more useful for the next step. E-0012 (the running experiment targeting agreement under answer-preserving shuffles) already addresses C-0042 (the hypothesis that the more stable compressed configuration wins on the benchmark). The queue records no analyzed result. [OBS:STATE.yaml] A asks a question the overall agreement rate cannot answer: when a configuration repeats itself, how often does it repeat the correct answer? B’s strongest contribution is a later test of whether stability ranks configurations beyond the original pair. [INFER]

## Candidate A

**Fatal flaws.** None identified. A makes its estimate of zero additional GPU-hours conditional on recovering the original item, shuffled answers, and gold label. It also specifies an inconclusive outcome if those records are missing. [OBS:candidates/A.md]

**Evidence.** The archived comparison supports A’s motivation. At 5.762 GiB, both configurations attained a gold first-token top-1 rate of 1.000, yet the knapsack baseline alone answered 38 items correctly and the search-selected configuration (`s0le`) alone answered five correctly. Those counts establish a difference in full-answer correctness. They leave its relationship to shuffling open. [OBS:knowledge/claims.jsonl] A accurately cites Lu et al. for the narrower finding that demonstration order can change few-shot classification performance. [*Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity*](https://arxiv.org/abs/2104.08786) [FACT:arXiv:2104.08786]

**Fixable weaknesses.** With one accepted answer per item, \(k\) correct outputs among \(m\) shuffles yield exactly \(k(k-1)/[m(m-1)]\) same-correct pairs. A higher same-correct rate can therefore follow directly from higher accuracy. Report per-item accuracy alongside the decomposition and describe the components as accounting for the observed agreement difference. They cannot establish that stability caused the archived wins. Also reconcile pairs containing invalid outputs with the original parser’s numerator and denominator, so the components reproduce the original statistic. [INFER]

**Unique value.** The constructed outputs `A,A,B` and `B,B,A`, with gold answer `A`, both give one agreeing pair out of three. Only the first repeats the correct answer. This fixture tests exactly the distinction A claims to measure. Resampling whole items with both configurations and all permutations retained also preserves the pairing behind the comparison. [INFER]

**Clarity.** Replace “reuse one completed E-0012 run” with “once outputs from the running experiment are available.” Identify the four signed predictions as comparisons with the archived benchmark at each memory budget. The ledger supplies one predicted sign per budget, so any task-specific signs should be reported separately from that decision. [OBS:STATE.yaml] [OBS:knowledge/claims.jsonl]

## Candidate B

**Fatal flaw for the top recommendation.** B recommends launching a four-budget synthetic probe without identifying what the running experiment leaves unmeasured. The queue explicitly lists E-0012 as running against the same claim. Its full protocol is unavailable here, so exact duplication is uncertain, but B gives no basis for a second launch before checking its coverage. [OBS:STATE.yaml] [INFER]

**Evidence problems.** B turns a gold first-token top-1 *rate* of 1.000 into a token *probability* of 1.000. A token can rank first with probability well below one, so the archive cannot support B’s conclusion about confidence. [OBS:knowledge/claims.jsonl] B also undercounts its proposed workload. Two generators × 120 items × eight shuffles × nine configurations gives **17,280 prompt evaluations**. At B’s assumed seven seconds each, that is 33.6 GPU-hours, or 36.6 including its control allowance. This remains below the 64 GPU-hour cap, but materially changes the cost comparison. The timing is an assumption, not a measured run. [OBS:candidates/B.md] [INFER]

**Fixable weaknesses.** A deliberately damaged configuration can repeat the same wrong answer on every shuffle. Requiring its agreement to fall below the 16-bit floating-point reference (FP16) would reject a valid measurement of precisely that behavior. Likewise, an interval containing zero leaves the ranking unresolved. The ledger’s stated falsifiers are opposite signs at two or more budgets, or agreement above 0.98 in every arm. Preserve those decision rules. [OBS:knowledge/claims.jsonl] [INFER] The historical-item proposal also treats correction of FP16 errors and shuffle instability as competing explanations, although a configuration can correct an FP16 error on the original ordering and change its answer on later shuffles. Report both properties on the same items before attributing wins to either. [INFER]

**Unique value.** Testing a separately sampled pool of memory-feasible configurations would address whether agreement ranks candidates beyond the knapsack–`s0le` pair. Retain that question for when independent benchmark scores exist. B’s proposal to track the position of the answer-bearing document is also worth retaining if the running experiment saved document order. It could identify whether an aggregate stability difference is concentrated at particular positions. [OBS:candidates/B.md] [INFER]

**Clarity.** “Partial correlation with FP16 match, across items” leaves the outcome variable unspecified and mixes an item-level measurement with a budget-level ranking. Define the two variables, the adjustment variable, and the unit of observation before interpreting that statistic. Define `J`, the existing search score, when introducing the independent-pool comparison, and specify whether its interval estimates a single rank correlation or the difference between two correlations. [INFER]

## Head-to-head judgment

Prefer A. Its correct-versus-wrong decomposition can extract a new observation from the running experiment at zero additional GPU cost if item-level answers survive. B’s independent-pool test addresses a valuable later question, but its immediate launch recommendation overlooks work already in progress. [INFER]

```verdict
preferred: A
fatal:
  A: []
  B:
    - "The top recommendation launches another four-budget probe without establishing what the running experiment leaves untested."
fabrication_suspected:
  A: []
  B: []
```