Candidate B is the stronger design for determining whether the project has unused benchmark items for a fresh evaluation. Recovering one genuinely unused PopQA question cluster would establish an inventory error, while documenting prior use of every cluster in a different required task would independently establish scarcity. Both findings could hold. [INFER] Candidate A contributes a useful retrospective comparison, but its inventory rules can certify the wrong items, and its proposed grid runs cannot resolve the registered joint-power question. [INFER]

## Candidate A

**Fatal flaws**

1. A would return a question cluster to the fresh pool whenever its only recorded exclusion was inferred. The failed audit of E-0001 (the fresh-item inventory and historical-output replay) found historical hashes whose overlap with required tasks remained unresolved. An unused reconstruction can explain a faulty exclusion, yet another historical prompt could still have exposed the same question. Conversely, A would certify LongBench exhaustion when the historical row count equals the pool size. Two historical rows can cover the same cluster and leave another unseen. Both errors could change which items enter a prospective verdict. [OBS:experiment/audit_codex.md] [INFER]
2. A would generate grid-baseline outputs at the two target memory budgets and then estimate the probability of a significant loss at any of the eight other budgets. The registered verdict compares a selected configuration with both grid and knapsack across all ten budgets. The grid lacks HELMET-200 outputs at every budget, so the proposed runs leave the non-target comparisons missing. Verified fresh sample sizes are a separate prerequisite for estimating prospective power. [OBS:experiment/prereg.md] [OBS:process/directives.md] [INFER]
3. A would refute C-0023 (the claim that paired variability limits joint power) from a sufficiently small median effect threshold. The ledger requires a threshold of at most 1.0 macro-score point **for every configuration used to estimate variance**, together with a false-loss probability of at most 0.10 in the primary scenario. A median can pass while an individual configuration fails, and either quantity can remain between the registered support and refutation thresholds. [OBS:knowledge/claims.jsonl] [INFER]

**Evidence problems.** The audit supports A’s account of how candidate prompt reconstructions entered the PopQA inventory. It establishes that the three exclusions need checking. Their actual exposure status remains unknown. A’s retrospective proposal also invokes a TREC classification gain against a 16-bit floating-point model to explain a knapsack gain against another compressed configuration. Those comparisons have different baselines, so the former cannot establish the source of the latter. [OBS:experiment/audit_codex.md] [OBS:candidates/A.md] [INFER]

**Fixable weaknesses.** For the retrospective comparison, specify the six-task weights and jointly resample the six-task and eight-family scores to estimate their *difference*. Their shared tasks induce dependence, and overlap of two separate confidence intervals does not quantify the discrepancy. Define what happens at seven agreeing budgets out of ten, which falls between A’s proposed thresholds. Keep any conclusion specific to the archived configurations and items. [OBS:candidates/A.md] [INFER]

**Unique value.** Comparing the reduced and full scores on the same archived configurations could show the PI whether omitting task families reversed a historical conclusion at either target budget. That is directly relevant to interpreting a six-task diagnostic, even though a fresh eight-family verdict and a comparison against grid would remain open. [INFER]

**Clarity.** Define `s0le` as the archived comparison configuration and explain how task scores enter each average. Replace “a prompt hash contains the cluster’s normalized query” with the operation an auditor can reproduce: match the complete reconstructed prompt to its historical hash, then identify the question or demonstration within that matched prompt. Removing a row ID from a fixture need not erase the witness if the stored prompt still identifies the question. [OBS:candidates/A.md] [INFER]

## Candidate B

**Fatal flaws.** I found none in the two proposed diagnostics. B distinguishes C-0029 (an inferred demonstration wrongly excluded a genuinely fresh cluster) from C-0022 (at least one required task has exhausted its fresh clusters). It also correctly leaves C-0014 (the effect size detectable against both baselines) open under either inventory outcome. [OBS:knowledge/claims.jsonl] [OBS:experiment/audit_codex.md] [INFER]

**Evidence problems.** B accurately attributes the disputed PopQA exclusions to the failed audit and uses the benchmark paper only to describe the public dataset. I verified the cited title and identifier. The project’s exposure history still has to come from its own archive. [OBS:experiment/audit_codex.md] [*LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*](https://arxiv.org/abs/2308.14508) [FACT:arXiv:2308.14508]

**Fixable weaknesses.** B starts its exhaustion search among provisionally exhausted tasks. Specify the stopping rule in both directions: stop after one fully witnessed exhausted task establishes scarcity, or extend certification to **every required task** before declaring scarcity falsified. Also specify which plausible archive files must be cleared before calling a cluster fresh, and which source-revision or manifest evidence can establish that a file is disjoint. This matters because the previous audit found hashes with no task attribution. [OBS:experiment/audit_codex.md] [OBS:knowledge/claims.jsonl] [INFER]

**Unique value.** B supplies two discriminating controls. A rejected reconstruction differing from a logged prompt by one demonstration tests whether the scanner assigns exposure to the wrong question. A fixture with two rows exposing the same cluster tests whether equal counts can conceal an unused question. Each control reproduces a specific way the previous inventory could reach the wrong conclusion. [OBS:experiment/audit_codex.md] [INFER]

**Clarity.** B’s outcome tables are understandable on their own. The remaining phrase to unpack is “standard error unestimable”: with only one recovered independent question cluster, the project could correct its inventory count, but could not estimate between-cluster variation for that task. [OBS:process/directives.md] [INFER]

## Head-to-head judgment

Prefer B. Its three-question PopQA trace has a bounded starting point and a valid unresolved outcome when historical evidence runs out. Retain A’s paired retrospective comparison as a secondary diagnostic for the PI’s six-task decision. [INFER]

```verdict
preferred: B
fatal:
  A:
    - "Inferred-only exclusions and equal row counts can yield false freshness or exhaustion certificates."
    - "Two target-budget grid runs cannot determine the ten-budget joint verdict."
    - "The proposed variance refutation omits the every-configuration and false-loss requirements."
  B: []
fabrication_suspected:
  A: []
  B: []
```