Both drafts and both reviews are read; I'm writing the merged synthesis now.

# Synthesis — iteration 16, stage S1 (diagnose), thread T07, claim C-0038

**Summary.** Both candidates set out to test C-0038. That claim says at least 10% of uniformly sampled, memory-feasible Qwen3-8B 16K configurations score at or above the knapsack baseline on fresh six-task items at both 5.155 and 5.762 GiB. If it holds, the five archived calibration-selected arms lost only because there were too few of them. The candidates agree that the decisive measurement is a verdict-scored uniform sample, which nobody has ever run. They disagree on how to fit it under the 64 GPU-h cap, and on whether a zero-GPU analysis of archived outputs can stand in for it.

After review, the merged plan keeps the uniform pilot from Candidate A and B's Proposal 2 as the main experiment. It adds a hard cost gate and a minimum sample size so that the pilot can actually reject C-0038. Candidate B's archived spread analysis survives only as a descriptive measurement, and its use as a refutation screen is dropped. I am moderately confident in this plan. The main unknown is the GPU cost of one six-task pass per configuration, which nobody has measured.

## 1. Convergent

- **The missing measurement is a metric-free uniform sample scored on verdict items.** No such sample has ever been scored [OBS:knowledge/claims.jsonl]. The five archived knapsack-independent arms lose to the knapsack even under best-of-five selection, by 1.01 macro points at 5.155 GiB and 0.92 at 5.762 GiB on the eight-family verdict [OBS:CHARTER.md]. Because those arms were chosen by a calibration score, they say nothing about how common winners are among uniform draws [INFER].
- **The design:** draw configurations uniformly from the joint space of weight bits, KV-cache bits and group sizes, and ThinK pruning at each target budget. Fix the seeds and the sampler before any scoring. Score every draw and the unchanged knapsack on the same fresh items from the six tasks json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77 and clinic150. Report results per task and per budget, with generated tokens and logits [INFER].
- **The hit count alone is weak evidence.** One winner per budget shows that winners exist on that panel but does not estimate their prevalence. Zero winners in a small sample is a likely outcome even if prevalence is 10% [INFER].
- **Cost must be measured, not assumed.** Time a one-item smoke test per task first, and shrink or abort if the projected total breaks the cap. The only throughput on record is about 4.4 A100-h per full verdict row, from R15: 105 A100-h for 24 rows [OBS:context/PROJECT_recent.md].

## 2. Divergent (survived review)

- **A: sampler validation.** On a small allocation space that can be enumerated exactly, where early choices have unequal numbers of feasible completions, compare the sampler's inclusion probabilities against exact enumeration. This catches a sampler that picks each local option uniformly but over-samples some complete configurations. Both reviews asked to keep it [INFER].
- **A: joint cluster resampling.** Resample independent source/query clusters within each task, jointly across all draws and the shared knapsack baseline. Report how often each configuration's sign flips. This separates "how many configurations won on these items" from "how well these items resolve the differences" [INFER].
- **A: simultaneous bounds.** Zero winners out of 30 gives a one-sided 95% upper bound of 9.50% for one prespecified budget. A Bonferroni bound over two budgets is about 11.6%. The single-budget bound must not be reused after looking at both budgets [INFER].
- **A: self-comparison check.** Compare the baseline output file with itself. Every difference must be exactly zero, and an exact tie counts as a match [INFER].
- **B: graveyard handling.** G-0091 is the R15 test that was never run: a witness count over the search archive, forecast at about 1% prevalence and costed at about 300 A100-h [OBS:knowledge/graveyard.jsonl]. Its revive condition is "a new mechanism with a stated prediction that differs on a named observation". C-0038 names one: pool size plus noise, predicting at least 10% prevalence where G-0091 forecast about 1%. The merged design also differs from G-0091 in two ways. It samples the full feasible space instead of the search archive, and it is capped at 64 GPU-h instead of about 300 [INFER].
- **B: explicit far-tail rival (H2).** The rival is that the knapsack sits far in the uniform tail, with 1% prevalence or less. That figure comes from the R15 forecast, which was never measured and applied to a different population (the archive) [OBS:knowledge/graveyard.jsonl]. The rival is added below as C-0046.
- **B: replay check.** Rescore the knapsack on a small slice of archived items and require token-for-token agreement with the stored outputs. This catches scoring or decoding drift before the fresh comparison [INFER].
- **B: per-draw memory check.** Recompute each draw's memory with one byte formula covering every arm, and require memory ≤ b. This links to C-0037 (memory miscounting) [INFER].
- **B, demoted to descriptive: archived signal-versus-noise spread.** From stored outputs, estimate the noise-free spread between configurations and the sampling noise of one configuration's macro score at each budget. This is reported as description only. It may not move C-0038 to the graveyard, for the reasons given under Dropped [INFER].

## 3. Conflicts

| Conflict | Position A | Position B | Cheapest resolving action and cost |
|---|---|---|---|
| Can the uniform pilot fit 64 GPU-h with enough draws? | 30 draws per budget, about 1.03 GPU-h per run allowed | 6 draws per budget, about 3.5 A100-h per run assumed | A one-item timing smoke test per task on A100, under 1 GPU-h. The merged prereg makes this a hard gate. |
| Is the archived random-effects spread analysis allowed under the directive banning "additivity / decomposition analyses"? | (Review R2 raised this) | B treats it as allowed | A PI ruling, at no compute cost. Until the PI rules, the analysis is not queued. |
| Which reviewer's preference stands? | R2 prefers A: it measures the claimed quantity | R1 prefers B: graveyard handling and cost | Not resolved by argument. The merged design takes A's measurement and B's cost and graveyard discipline. |
| Rule for counting a configuration as feasible: hard cap only, or a band near the cap? | Hard cap only (memory ≤ b) | memory ≤ b and ≥ b − 1 grid step | Reviews found the "grid step" undefined in the joint space. Resolve before the draw with zero compute: compute the feasible-population size under both rules and use the hard cap as the primary rule. Prevalence can differ between the two rules. |

## 4. Dropped

- **B Proposal 1 as a refutation screen** (the rule "z ≥ 2.3 means C-0038 is likely refuted"). Both reviews call this fatal. Calibration selection raises the mean of the archived arms but also shrinks their spread, so the direction of bias is unknown. About five arms per budget give a very wide spread estimate, and the normal-tail assumption is untested. A standardized gap therefore neither bounds nor identifies uniform prevalence.
- **B Proposal 2's z-based decision rule.** The same normal-tail conversion is invalid. With 6 draws, the interval for z would span both thresholds. B also stated the miss probability wrongly: at 10% prevalence, 6 draws miss every winner with probability 0.9⁶ = 53.1%, not 47%.
- **B Proposal 3 (re-measuring knapsack minus s0le on fresh six-task items) as a test of C-0038.** s0le is our J search pick. The proposal changes the items and the task weights together, so a smaller gap could not be attributed to noise. Even a real reversal would leave uniform prevalence unknown. The s0le row may still ride along as an optional comparator if the budget allows, but it decides nothing here. Its noise question belongs to thread T05 (C-0033, search seeds selecting distinct near-ties) or to main (C-0036).
- **A's design as written, with 30 draws at an assumed ~1.03 GPU-h per run.** R1 judged it very likely to exceed the cap. It is kept but put behind the measured-cost gate and the minimum sample size below.

## 5. Ranked shortlist

1. **Gated uniform pilot (E-T07a, about 64 GPU-h at most).** This is the only experiment that measures the quantity C-0038 claims. With at least 15 draws per budget, finding zero winners at both budgets is unlikely under C-0038 (0.9³⁰ ≈ 4.2%), so the pilot can reject it.
2. **Descriptive archived spread (0 GPU-h).** It is held until the PI rules on the decomposition directive. Its only use is to size expectations for the pilot.
3. **s0le fresh-item row.** Optional, only on budget slack. It belongs to T05 or main.

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0046","kind":"hypothesis","title":"Knapsack lies in far uniform tail","statement":"At each of 5.155 and 5.762 GiB on Qwen3-8B 16K, at most about 1% of uniformly sampled memory-feasible configurations score at or above the unchanged knapsack on fresh six-task items, so pool size alone cannot explain the archived losses.","status":"hypothesized","evidence":[{"type":"log","ref":"context/LEDGER.md"}],"parents":["C-0011"],"predictions":["In a uniform sample of at least 15 feasible configurations per target scored on a common fresh six-task panel, zero configurations reach the knapsack's equal-weight six-task mean at both 5.155 and 5.762 GiB."],"falsified_by":"Two or more of at least 15 uniform draws at either target budget match or beat the knapsack's equal-weight six-task mean on the frozen fresh panel, which is unlikely (below about 4%) if prevalence is 1% or less.","source":"B"}
{"op":"update","id":"C-0038","status":"hypothesized","notes":"Iteration 16 S1: the test is a gated uniform pilot with at least 15 draws per target on a common fresh six-task panel; zero winners at both targets would reject the at-least-10% claim (probability 0.9^30, about 4.2%, if the claim holds). Archived spread analysis may only describe, never refute. G-0091 revive condition is met because C-0038 predicts at least 10% prevalence where G-0091 forecast about 1%, and the design samples the full feasible space under a 64 GPU-h cap."}
```

```concept
flowchart LR
  S["uniform sampler over W/KV/ThinK, memory ≤ b (changed)"] --> C[30+ draws per budget]
  K[knapsack unchanged] --> P
  C --> P[fresh six-task panel, same items]
  P --> D[paired per-task differences vs knapsack]
  D --> W[winner count per budget]
  D --> R[joint cluster resampling]
```

~~~prereg
# Preregistration — E-T07a: Gated uniform-sample winner prevalence at 5.155 and 5.762 GiB

**In plain words:** We draw memory-feasible compression configurations at random and score each one against the unchanged knapsack baseline on the same fresh test items. If winners are common (at least 10%), a random pool of 15 or more per budget should contain some. If no draw wins at either budget, then "winners are common" becomes very unlikely, and the knapsack's win is not just a small-pool artefact.

- Type: discriminative
- Target claims: C-0038, C-0046
- Depends on: none
- Question: What fraction of uniformly drawn feasible configurations match or beat the knapsack on a frozen fresh six-task panel at each target budget?

## Machine-readable predictions
```predictions
- claim: C-0038
  metric: winners_both_budgets_zero
  group: uniform
  direction: below
  threshold: 0.5
  why: "if C-0038 holds, at least one budget has a winner (indicator 0); an indicator of 1 (zero winners at both) rejects it at about the 4% level for n>=15 per budget"
- claim: C-0046
  metric: max_winner_count_per_budget
  group: uniform
  direction: below
  threshold: 1.5
  why: "if the knapsack is in a 1%-or-less tail, no budget should show two or more winners"
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0038: at least 10% of draws are winners at each budget | At least one winner at one or more budgets (probability at least 1 − 0.9^(2n)) | Zero winners at both budgets |
| C-0046: 1% or fewer are winners | At most one winner per budget | Two or more winners at some budget |
| Item noise dominates (measurement question, not a rival) | Winner identities and count change under cluster resampling (sign-flip rate above 0.3 for draws near zero) | Signs stable under resampling |

## Design
- Manipulated variable: the configuration, drawn uniformly (with equal inclusion probability over distinct deployed configurations) from the legal per-linear weight bits, per-layer K/V bits and group sizes, and ThinK pruning ratios, subject to recomputed memory ≤ b.
- Controlled variables: the item panel, decoding settings, GPU type (A100-80GB only), AWQ calibration, and the byte formula.
- Strongest simple baseline: the unchanged knapsack pick at each budget. s0le is optional and only if budget remains.
- Model / data: Qwen3-8B at 16K. A common panel of fresh items from json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77 and clinic150, disjoint by source and query from the reserved final verdict items.
- Seeds: one recorded sampler seed per budget. Item resampling with 2000 joint cluster bootstraps, using seeds 0, 1 and 2 for the replicate checks.
- Cost gate (before any draw is scored): time a one-item smoke run per task. Let c be the projected A100-h for one configuration's full panel pass. n = floor((60 − pilot hours) / (2c)) − 1 per budget. If n < 15, abort with outcome I and draw nothing. If n ≥ 15, take min(n, 30), and shrink the panel only if each task still keeps at least 30 independent clusters.
- Known-answer / sanity tests: (1) Sampler: on an enumerable toy space with unequal completion counts, inclusion probabilities must match exact enumeration (chi-square p > 0.01). (2) The knapsack output compared with itself must give every difference exactly 0, counted as a match. (3) Rescore the knapsack on 20 archived items, requiring token-for-token match with the stored outputs. (4) Plant a +2 point shift in one copied arm and recover it inside its interval. (5) Every draw's recomputed memory must be ≤ b. A failed check means outcome I.

## Metrics
- Primary: the winner count per budget. A winner is a draw whose equal-weight mean of per-task paired differences from the knapsack is ≥ 0 on the frozen panel. Also the indicator `winners_both_budgets_zero` and `max_winner_count_per_budget`.
- Secondary: the full distribution of the six-task differences per budget and per task. Per-draw sign-flip rate under joint cluster resampling. Exact Clopper–Pearson intervals for prevalence per budget, Bonferroni-adjusted when stated jointly. Generated tokens and answer-token logits for every winner and for the closest non-winner.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Zero winners at both budgets (n ≥ 15) | "Common winners" rejected on this panel | C-0038 refuted (after audit); C-0046 stays hypothesized | S8. Check the charter §8 kill condition jointly with the mechanism threads |
| At least one winner at each budget, with stable signs | Admissible winners exist on fresh items | C-0038 supported only if the simultaneous lower bounds reach 10%; otherwise it stays hypothesized and is noted as existence shown. C-0046 refuted if a budget has 2 or more winners | S8. Then propose a search method that samples more widely |
| Winners only at one budget, or signs unstable | Mixed result, or noise-dominated | No change; a new panel is needed for the same locked draws | S8 |
| Cost gate fails or a sanity check fails | Inconclusive (I) | None | Stay in S1 |

## Budget
- Max GPU-hours: 64 (A100), including the smoke run.
- Max wall-clock: 5 days (queue congestion).

## Pseudocode
```
smoke = time_one_item_per_task(knapsack); c = project(smoke)
n = floor((60 - pilot_h)/(2*c)) - 1; if n < 15: return "I"
assert sampler_exact_check(toy_space)
for b in [5.155, 5.762]:
    draws[b] = uniform_feasible(seed[b], n=min(n,30), mem_le=b)
    assert all(recompute_bytes(d) <= b for d in draws[b])
    K = score(knapsack[b], panel); assert replay_match(knapsack[b], archived_20)
    for d in draws[b]: diff[d] = mean_t(score_t(d) - K_t)
    wins[b] = sum(diff >= 0); boot = joint_cluster_bootstrap(diff, 2000)
write metrics.json(winners_both_budgets_zero, max_winner_count_per_budget, per-task tables, CIs, flip rates)
```
~~~

~~~brief
**What changed.** The test of "the knapsack only won because the competing pool was small" now has a runnable, budget-capped design with a cost gate, plus an explicit rival: "the knapsack sits in the far tail".
**Question.** If we draw memory-feasible compression configurations at random, how many match or beat the knapsack baseline on fresh test items at 5.155 and 5.762 GiB?
**Result.** We propose one experiment, E-T07a (uniform-sample pilot). A one-item timing test comes first. If at least 15 random configurations per budget fit within 64 GPU-hours, each one and the knapsack are scored on the same fresh items from six task families, with per-task results, tokens and logits.
**Why we think so.** Reasoning only. No random sample has ever been scored on benchmarks. The five archived alternatives were chosen by a calibration score, so their losses (1.01 and 0.92 macro points) say nothing about how common winners are.
**What would prove it wrong.** Zero winners at both budgets with at least 15 draws each. That would happen only about 4% of the time if winners were really 10% common.
**Disagreements.** The two models differed on whether a zero-GPU analysis of archived score spread can rule out the idea. Both reviews say it cannot, so it is kept for description only. Whether that analysis breaks the "no decomposition analyses" rule needs your ruling.
**Next.** Timing smoke test (under 1 GPU-hour), then the pilot (at most 64 A100 GPU-hours), or a stop if the timing shows fewer than 15 draws per budget would fit.
~~~