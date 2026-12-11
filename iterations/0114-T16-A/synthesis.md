E-0034 (half-batch compression-search replay) met the preregistered numerical kill condition for allocation coverage. I reproduced the result from the source archive, but the engine recorded `none` because its audit checker counted 520 seed evaluations as 520 independent trajectories. A separate, exploratory check found that selecting 25 proposals by how closely they fit the memory caps recovered all the gain available from evaluating all 50 on this one trajectory. The next test should establish whether that result transfers. [OBS:results_inbox/E-0034/results/round_cap_policy.csv] [OBS:results_inbox/E-0034/verdict.json] [INFER]

## Analysis

### Preregistered decision

C-0126 (pooled allocation coverage improves gain recovery) predicted that each batch’s 25 most diverse feasible allocations would recover at least **10 percentage points** more calibration gain than the best registered equal-count rival, both overall and in rounds 100–200. Both margins had to survive deletion of any one round. The kill rule was met if the *largest* overall advantage, including the full slice and every single-round deletion, was at most **0 percentage points**. The engine checks binary indicators for these inclusive thresholds. [OBS:results_inbox/E-0034/prereg.md]

The replay used one Qwen3-8B search trajectory, with 520 initial evaluations followed by 200 batches of 50 proposals. The calibration score \(J\) is the existing Jensen–Shannon divergence to the full-precision reference, with lower values preferred. For each cap and round, recovery is the proportional decrease from the entering incumbent’s score. The pooled figure divides summed recovery by the summed gain from evaluating all 50 proposals. The historical state was held fixed for every policy and every deletion. [OBS:results_inbox/E-0034/prereg.md]

| Slice | Productive rounds | Allocation coverage | Memory-distance coverage | First 25 | Exact uniform expectation | Historical score rank |
|---|---:|---:|---:|---:|---:|---:|
| All 200 rounds | 38 | 34.95% | 55.09% | 38.84% | 51.39% | 70.34% |
| Rounds 100–200 | 12 of 101 | 9.15% | 33.80% | 39.69% | 50.00% | 85.96% |

All percentages are relative to the gain from evaluating all 50 proposals in each batch. Historical score rank used the mean score of the closest earlier allocations and was the strongest registered rival in both slices and after every deletion. Coverage trailed it by **35.39 percentage points overall** and **76.81 points late**. The single-round deletion ranges were **−53.40 to −18.71 points overall** and **−84.34 to −70.81 points late**. The largest round supplied 20.51% of available gain overall and 20.56% late. These ranges measure sensitivity within the only trajectory, so there is no between-seed mean or spread to estimate. [OBS:results_inbox/E-0034/results/round_cap_policy.csv]

The recomputed indicators were **0, 0, 1** for the overall win, late win, and overall kill rows. That is a **numerical KILL under the locked rule**. The engine’s `none` is consistent with withholding a formal verdict after a failed audit. C-0126 should stay hypothesized until the approved re-audit passes and the independent reviewer endorses refutation. [OBS:results_inbox/E-0034/results/metrics.json] [OBS:results_inbox/E-0034/audit.json] [OBS:results_inbox/E-0034/verdict.json] [OBS:process/directives.md] [INFER]

### Recovery by memory cap

Each policy cell gives overall / late recovery as a percentage of the gain from all 50 proposals at that cap. A dash indicates zero available gain, making the ratio undefined. [OBS:results_inbox/E-0034/results/round_cap_policy.csv]

| Cap (GiB) | Productive rounds | Allocation coverage | Memory-distance coverage | First 25 | Exact uniform | Score rank |
|---|---:|---:|---:|---:|---:|---:|
| 4.548 | 4 / 1 | 89.6 / 100 | 92.0 / 100 | 100 / 100 | 50.0 / 50.0 | 0 / 0 |
| 4.750 | 6 / 2 | 34.4 / 0 | 13.5 / 32.3 | 65.6 / 100 | 50.0 / 50.0 | 0 / 0 |
| 4.953 | 4 / 0 | 0 / — | 54.9 / — | 26.4 / — | 50.0 / — | 73.6 / — |
| 5.155 | 5 / 2 | 58.9 / 0 | 86.4 / 80.1 | 72.9 / 80.1 | 51.2 / 50.0 | 100 / 100 |
| 5.357 | 6 / 2 | 45.1 / 0 | 23.9 / 40.2 | 40.3 / 40.2 | 50.0 / 50.0 | 100 / 100 |
| 5.559 | 5 / 1 | 9.1 / 0 | 84.9 / 0 | 1.0 / 0 | 54.7 / 50.0 | 100 / 100 |
| 5.762 | 4 / 1 | 26.0 / 100 | 29.2 / 0 | 24.2 / 0 | 50.0 / 50.0 | 100 / 100 |
| 5.964 | 3 / 2 | 79.0 / 3.5 | 21.7 / 100 | 0 / 0 | 50.0 / 50.0 | 100 / 100 |
| 6.165 | 0 / 0 | — / — | — / — | — / — | — / — | — / — |
| 6.368 | 2 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 50.0 / 50.0 | 100 / 100 |

At 5.155 GiB, coverage missed the round-174 final improvement of **1.660% of the entering score**. Score rank, memory-distance coverage, and the first 25 each captured it. At 5.762 GiB, coverage and score rank both captured the round-149 final improvement of **1.147% of the entering score**. That was the only productive late round at that cap, so deleting it leaves the cap-specific ratio undefined. The registered pooled ratios remained defined. [OBS:results_inbox/E-0034/results/round_cap_policy.csv]

### Verification and deviations

- I checked all seven input hashes against the full-job record and recomputed all 12,000 recovery rows from the archived scores, exact memory caps, and recorded selections. All 200 batch boundaries, all ten final minima, and all 800 recorded sets of 25 unique in-batch IDs checked out. I independently reproduced the score-ranker selections in all 200 rounds and both diversity policies in five spot-check rounds, including both target final-improvement rounds. [OBS:results_inbox/E-0034/results/jobs.jsonl] [OBS:results_inbox/E-0034/results/selections.jsonl]
- The runner reported all 22 checks passed, including exactly 50% expected uniform recovery for a planted single improving proposal, exact-cap inclusion, over-cap representative exclusion, and the inclusive decision boundaries. I reproduced the uniform calculation from archived scores. The executor described a score-permutation check, but the code simply repeats selection with the same inputs. The selection function receives only earlier scores, and an independent reconstruction using earlier scores reproduced the recorded ranker selections. The executor’s numerical tables agree with my reconstruction. [OBS:results_inbox/E-0034/results/summary.json] [OBS:results_inbox/E-0034/exec_report.md] [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/rloop/pooled_feasible_cover_replay.py]
- The audit parser read “520 seed evaluations” as a required count of independent units. The locked preregistration specifies **one** trajectory and one pooled value per indicator. The approved zero-GPU re-audit of the existing outputs has no recorded result yet. Separately, the smoke wrapper timed out during cleanup after the Python test completed. Its adopted job record charged 0.243 GPU-hours, while the smoke log shows no GPU and the full job records zero GPU-hours. The post-smoke rewrite of the uniform expectation is algebraically equivalent and removes a floating-point artifact. [OBS:results_inbox/E-0034/prereg.md] [OBS:results_inbox/E-0034/audit_feedback.md] [OBS:results_inbox/E-0034/results/jobs.jsonl] [OBS:results_inbox/E-0034/exec_report.md] [OBS:process/directives.md]

### Exploratory result

I used the same archived batches and the same 25-proposal allowance to compare three selectors after seeing the registered result. Selecting the 25 closest to any incumbent for a cap they fit, measured in **allocation differences**, recovered **95.69% overall and 100% late**. Selecting by **absolute memory distance** to those incumbents recovered **100% in both slices**. A rule using just the **smallest nonnegative gap to any of the ten fixed caps** also recovered **100% in both slices**, including all 39 cap-round cells with positive gain. Selecting the smallest allocations recovered **40.42% overall and 16.99% late**, so low memory use alone does not explain the pattern. None of the 39 productive cells was in a batch where the policy had 25 or fewer eligible proposals and therefore selected them all automatically. [OBS:results_inbox/E-0034/results/round_cap_policy.csv] [OBS:results_inbox/E-0034/prereg.md]

These comparisons make memory-cap proximity a stronger explanation of recovery on this trace than allocation proximity alone. Exact repeat lookup is also implausible here because none of the 10,000 proposals had zero allocation distance to an earlier row. The main remaining confound is the archive generator, which already used a surrogate to select proposals along a memory–quality frontier. All replay policies also inherited the history created by evaluating all 50 proposals, so recovery after those scores are withheld in a live search is unknown. This analysis proposes adding the memory-only selector as an equal-count control for C-0094 (what limits fixed-cost joint compression search), whose candidate-generation question remains distinct. [OBS:context/INDEX.md] [OBS:results_inbox/E-0034/prereg.md] [INFER]

## Open questions

**Does near-cap enrichment transfer?** Freeze the cap-only rule before opening the scores of a separate compatible trajectory. Use the same 25-of-50 allowance and compare it with exact uniform selection, historical score rank, and allocation distance after matching proposals for cap eligibility and unused memory. A result at or below uniform recovery overall would falsify the enrichment prediction on that trajectory. A live trial would then need to update each arm using only its own fully evaluated proposals. Fresh benchmark items would judge any eventual picks against grid and knapsack at equal memory. [INFER]

**What would justify a new method?** G-0093 (the archived surrogate-guided product search) is the nearest project precedent. The new question is whether a derived cap-specific acquisition improves over the simple cap-only control across independent trajectories. Verified work on local search in mixed spaces and on discrete acquisition shows precedents for exploiting neighborhoods. Verified work on constrained optimization also covers cases where feasibility is expensive to learn. Here feasibility is available from the memory calculation, and the unresolved question is whether it already explains the apparent value of allocation locality. [OBS:knowledge/graveyard.jsonl] [FACT:arXiv:2307.00618] [FACT:arXiv:2605.10856] [FACT:arXiv:1403.5607] [Bounce](https://arxiv.org/abs/2307.00618), [discrete acquisition](https://arxiv.org/abs/2605.10856), [optimization with unknown constraints](https://arxiv.org/abs/1403.5607).

## Ranked shortlist

1. **Preregister a zero-GPU test on a separate trajectory.** Use cap proximity as the primary control and measure whether allocation locality adds recovery at matched memory. [INFER]
2. **Apply the approved re-audit to the existing replay.** If it passes and the reviewer agrees, refute and archive C-0126. Reopen coverage only if an independent frozen replay clears both original 10-point margins against cap proximity as well as the original rivals. C-0120 (the earlier coverage hypothesis with separate target-cap predictions) remains unconfirmed after its earlier experiment failed admission. [OBS:process/directives.md] [OBS:research/T16.md] [INFER]

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0126","status":"hypothesized","evidence":[{"type":"experiment","ref":"E-0034"}],"notes":"The half-batch compression-search replay met the numerical kill condition with a maximum overall advantage of minus 18.71 percentage points, but the engine withheld a verdict after an audit unit-count error. Refutation requires the approved re-audit to pass and independent reviewer endorsement."}
{"op":"add","id":"C-0132","kind":"observation","title":"Historical score rank beats allocation coverage","statement":"In the unaudited Qwen3-8B half-batch replay, historical nearest-neighbor score rank recovered 70.34% of full-batch calibration gain overall and 85.96% in rounds 100–200, versus 34.95% and 9.15% for allocation coverage on the same trajectory at 25 of 50 evaluations per round.","status":"observed","evidence":[{"type":"experiment","ref":"E-0034"}],"parents":["C-0126"],"predictions":["Recomputing the pooled scores from the source archive and recorded selections gives an overall coverage advantage no greater than zero percentage points under every single-round deletion."],"falsified_by":"A faithful reconstruction from the hashed inputs yields a positive overall coverage advantage for at least one whole-round deletion or fails to reproduce the four full-slice recovery estimates within 0.01 percentage points.","source":"A"}
{"op":"add","id":"C-0133","kind":"observation","title":"Cap proximity recovers all archived gain","statement":"An exploratory calculation on the unaudited Qwen3-8B half-batch replay recovered 100% of full-batch calibration gain in all 39 productive cap-round cells by choosing the 25 proposals with the least unused memory below any feasible fixed cap.","status":"observed","evidence":[{"type":"experiment","ref":"E-0034"}],"parents":["C-0126","C-0132"],"predictions":["Reconstruction with exact archived caps and the registered allocation-hash and row-ID tie breaks reproduces the full-batch feasible minimum score in every productive cap-round cell."],"falsified_by":"A faithful reconstruction on the same archive finds at least one productive cap-round cell where the cap-proximity shortlist misses the full batch's best feasible calibration score.","notes":"This is an exploratory one-trajectory observation and needs a frozen test on an independent trajectory.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:2307.00618","title":"Bounce: Reliable High-Dimensional Bayesian Optimization for Combinatorial and Mixed Spaces"}
{"id":"arXiv:2605.10856","title":"Improving search efficiency via adaptive acquisition function selection in discrete black-box optimization"}
{"id":"arXiv:1403.5607","title":"Bayesian Optimization with Unknown Constraints"}
```

```searches-jsonl
{"query":"site:papers.nips.cc Scalable Global Optimization via Local Bayesian Optimization Eriksson 2019 TuRBO","where":"web","purpose":"Find prior work on exploiting local regions during expensive batched search.","found":[{"id":"arXiv:1910.01739","title":"Scalable Global Optimization via Local Bayesian Optimization","relevance":"partial","note":"Local probabilistic optimization is established precedent, but the paper does not address fixed-cap compression batches."}],"conclusion":"Treat locality as a known optimization principle and test its added value against the cap-only control."}
{"query":"site:arxiv.org combinatorial Bayesian optimization local search discrete Hamming loss BOCS COMBO 2021 bounce combinatorial Bayesian optimization","where":"web","purpose":"Find more direct precedents for exploitation in an allocation space with categorical coordinates.","found":[{"id":"arXiv:2307.00618","title":"Bounce: Reliable High-Dimensional Bayesian Optimization for Combinatorial and Mixed Spaces","relevance":"high","note":"Uses local trust regions and batch optimization in mixed spaces."},{"id":"arXiv:2605.10856","title":"Improving search efficiency via adaptive acquisition function selection in discrete black-box optimization","relevance":"partial","note":"Studies progress in Hamming neighborhoods on discrete test functions."},{"id":"arXiv:1902.00448","title":"Combinatorial Bayesian Optimization using the Graph Cartesian Product","relevance":"partial","note":"Models smoothness on combinatorial graphs using a diffusion kernel."}],"conclusion":"The precedent supports testing a local model, but the papers do not resolve the cap-proximity explanation on these archived batches."}
{"query":"https://arxiv.org/abs/2307.00618 and https://arxiv.org/html/2307.00618v2 (trust region)","where":"arXiv","purpose":"Verify the mixed-space method and its batched trust-region design.","found":[{"id":"arXiv:2307.00618","title":"Bounce: Reliable High-Dimensional Bayesian Optimization for Combinatorial and Mixed Spaces","relevance":"high","note":"The primary paper describes nested mixed-space embeddings, trust-region management and batch evaluations."}],"conclusion":"Bounce is a methods precedent for batched local search."}
{"query":"https://arxiv.org/abs/2605.10856 and https://arxiv.org/html/2605.10856v1 (Hamming distance)","where":"arXiv","purpose":"Verify the discrete experiments and their controls for proximity.","found":[{"id":"arXiv:2605.10856","title":"Improving search efficiency via adaptive acquisition function selection in discrete black-box optimization","relevance":"partial","note":"The paper compares approaches to escaping stagnation on binary optimization benchmarks, including a proximity-based control."}],"conclusion":"The paper supports including a proximity control and gives no compression result."}
{"query":"https://arxiv.org/abs/1910.01739 and https://arxiv.org/abs/1902.00448","where":"arXiv","purpose":"Verify the initial local-search and combinatorial-smoothness precedents.","found":[{"id":"arXiv:1910.01739","title":"Scalable Global Optimization via Local Bayesian Optimization","relevance":"partial","note":"Fits local models and allocates evaluations across regions."},{"id":"arXiv:1902.00448","title":"Combinatorial Bayesian Optimization using the Graph Cartesian Product","relevance":"partial","note":"Models categorical and ordinal search spaces through graph smoothness."}],"conclusion":"Both are broader precedents than the comparison between cap proximity and allocation distance."}
{"query":"site:arxiv.org resource constrained Bayesian optimization multiple memory budgets constrained expected improvement Bayesian optimization constraints Gelbart","where":"web","purpose":"Check whether known constrained optimization addresses the applicable memory setting.","found":[{"id":"arXiv:1403.5607","title":"Bayesian Optimization with Unknown Constraints","relevance":"partial","note":"Includes a neural-network memory example while treating feasibility as uncertain."}],"conclusion":"The pertinent distinction is exact feasibility versus a separately modeled constraint."}
{"query":"https://arxiv.org/abs/1403.5607","where":"arXiv","purpose":"Verify the scope of the constrained Bayesian optimization paper.","found":[{"id":"arXiv:1403.5607","title":"Bayesian Optimization with Unknown Constraints","relevance":"partial","note":"The primary paper studies noisy or unknown constraint functions and gives a memory-constrained tuning example."}],"conclusion":"The paper gives a constraint-handling precedent but does not settle the fixed-cap archive comparison."}
```

~~~brief
**What changed.** Allocation coverage failed its numerical test, and an exploratory check found that memory-cap proximity recovered every archived improvement with half the evaluations.

**Question.** Could we recover the calibration gain from 50 compression proposals by evaluating only 25, using diversity to choose them?

**Result.** In E-0034 (half-batch compression-search replay), allocation coverage recovered 34.95% of the gain overall and 9.15% late, versus 70.34% and 85.96% for ranking by historical scores. Even its most favorable overall comparison after removing one round was 18.71 percentage points behind. Selecting the 25 proposals with the least unused memory below a feasible cap recovered 100% in both slices in an exploratory calculation.

**Why we think so.** The figures were independently reconstructed from one archived trajectory. The formal audit remains failed because the checker treated 520 initial evaluations as independent trajectories. The cap-proximity result was discovered after examining the replay.

**What would prove it wrong.** A separate trajectory where the frozen cap-proximity rule recovers no more gain than uniform selection would falsify the proposed enrichment there.

**Disagreements.** No second-model verdict is available. The engine withheld its verdict even though the raw numbers meet the numerical kill rule.

**Next.** Preregister an independent archive test at zero graphics processing unit hours. Use cap proximity as the control before deciding whether allocation locality warrants a live test. Complete the already approved re-audit separately.
~~~

~~~research-md
# Finding useful compression allocations with fewer evaluations

## Problem

C-0114 (multi-budget compression-search efficiency) asks how to spend fewer complete evaluations when searching jointly over model-weight precision, key and value cache precision and grouping, and pruning under hard memory caps. In one Qwen3-8B trajectory, 162 of 200 batches improved none of the ten caps. The final improvements at the two main caps arrived in rounds 149 and 174. We want to know which properties of a proposal can identify an improving batch subset before scoring it.

## What is established

There is no formally audited replay result for this thread. E-0031 (first half-batch compression-search replay) failed admission before any job launched. E-0034 (pooled half-batch replay) completed, but the audit checker misread 520 initial evaluations as 520 independent trajectories. A re-audit of the existing outputs was approved.

From independently checked raw data for E-0034, selecting 25 out of 50 proposals by allocation diversity recovered 34.95% of available calibration gain overall and 9.15% in rounds 100–200. Historical score rank recovered 70.34% and 85.96%, respectively, on the same trajectory. Allocation coverage fell 18.71 percentage points short even in its most favorable overall single-round deletion, meeting the numerical kill criterion.

C-0133 (full archived gain from cap proximity) records an exploratory comparison. On the same trajectory, the 25 proposals with the least unused memory below a feasible cap recovered all available gain in all 39 productive combinations of cap and round. Selecting by similarity to the best known feasible allocations recovered 95.69% overall and 100% late. The memory-only result gives a concrete rival explanation for the apparent benefit of allocation similarity.

## Current hypotheses

C-0126 (pooled allocation coverage improves gain recovery) remains hypothesized in the ledger pending re-audit and independent review. Its predecessor, C-0120 (feasible allocation coverage improves batch yield), also remains hypothesized. The new question is whether proximity to a hard memory cap predicts improvement on another trajectory, and whether the arrangement of bits and pruning settings adds predictive value among proposals that use nearly the same memory.

## Tried and dropped

G-0093 (surrogate-guided product search) generated the historical trajectory and supplies the search baseline. G-0124 (crossed weight and cache configurations) recovered winners on a small archived grid without a benchmark verdict. The completed coverage replay gives no reason to spend another evaluation budget on a variant of the diversity selector.

## Open questions and next step

We do not know yet whether cap proximity transfers beyond the original proposal generator or trajectory. The cheapest check uses saved scores from a separate compatible trajectory, costs zero graphics processing unit hours, and compares frozen selectors with the same 25-of-50 allowance. If the pattern transfers, a live follow-up must let each policy update its own search using only the proposals it evaluates. Any eventual claim about better benchmark performance requires locked picks and fresh items judged against both grid and knapsack at equal memory.
~~~

```threads
threads:
  - problem: C-0114
    key_hypothesis: null
    key_solution: null
    why: "The allocation coverage prediction met its numerical kill rule, and the exploratory advantage of selecting proposals close to a memory cap needs a frozen test on a separate trajectory."
```

A new proposal can compare allocation locality against the stronger memory-only control while the approved re-audit proceeds. This thread has no queued experiments to cancel. [OBS:process/directives.md] [OBS:PROMPT.md] [INFER]

```vote
next: P
focus: [C-0114, C-0133]
reason: "For C-0114 (multi-budget compression-search efficiency), preregister an independent zero-GPU test of C-0133 (full archived gain from cap proximity) and measure whether allocation locality adds value at matched memory."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```