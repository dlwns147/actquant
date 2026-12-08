**Status:** I've read the candidates, both reviews and the checker's rejection notes, and I've calibrated the thresholds by hand. I'm writing the merged synthesis now.

# Synthesis — iteration 16, stage S1 (diagnose), thread T07, claim C-0038

**Summary.** Both candidates and both reviews looked at C-0038. C-0038 is the hypothesis that at least 10% of uniformly sampled, memory-feasible Qwen3-8B configurations at 16K context score at or above the knapsack baseline on fresh six-task items, at each of two memory budgets (5.155 and 5.762 GiB, where GiB means gibibytes). The knapsack baseline is the reference compression allocation: a multiple-choice knapsack over per-layer sensitivities measured against FP16. The merged result is one experiment. It takes Candidate A's paired uniform-sample design and adds Candidate B's rival hypotheses, archived-replay check and smoke-test-then-shrink cost rule. Its decision thresholds have been recalibrated so that each claim gets its own outcome. Both reviews judged Candidate B's archive-based screen unable to bound uniform prevalence, so it is dropped. I am moderately confident the merged design discriminates. Whether it fits the 64 GPU-hour cap is still unknown, and the design settles that with a timing smoke test before any main scoring.

**Terms used throughout.**
- **J** is the project's calibration score: token-averaged Jensen–Shannon divergence to FP16 on 16 gov_report documents.
- **s0le** is the configuration our J-based search picked.
- **W / KV / ThinK** are the three compression choices per layer: weight bit-width, key/value-cache bit-width, and ThinK key-channel pruning.
- The **six-task panel** uses json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77 and clinic150. These are the families that still have verified fresh items.
- **C-0036** is the open question of whether a six-task macro difference has the same sign as the historical eight-family macro difference on archived outputs.
- A **panel winner** is a sampled configuration whose equal-weighted mean of the six per-task paired differences from the knapsack is ≥ 0 on the frozen panel items. Exact ties count as matches.

**What the historical record does and does not say.** Five knapsack-independent configurations were selected by J-family calibration scores and scored on the historical eight-family evaluation. The best of the five still trailed the knapsack by 1.01 macro points at 5.155 GiB and 0.92 points at 5.762 GiB. [OBS:CHARTER.md] These are best-of-five deficits on a different endpoint and task mix. They give no prevalence estimate for uniformly drawn configurations. [INFER] Even an accurate uniform-prevalence estimate from the new experiment cannot establish *why* those five lost, because they were selected by calibration score and evaluated on a different task mix. [INFER]

**Relation to G-0091.** G-0091 is the shelved R15 "archive witness test". It was a proposal to draw uniformly from the historical *search archive* and count witnesses. Codex forecast about 1% prevalence for it, and it was costed at about 300 A100 GPU-hours and not run. [OBS:knowledge/graveyard.jsonl] The merged experiment does **not** re-run that design, and this synthesis does **not** declare G-0091's revive condition met. The new experiment is a test of a **distinct population**: all feasible deployments, not the search archive. It uses a distinct endpoint (a fresh six-task panel, not the archived verdict) and stays under the 64 GPU-hour cap. The roughly 1% forecast belonged to the archive population. Here it is used only as the parameter of a rival hypothesis, C-0046 below, not as a measured fact about the feasible space. [INFER]

---

## 1. Convergent

Both candidates support these points.

- **The missing measurement.** No metric-free uniform sample of feasible configurations has ever been verdict-scored. That measurement is what C-0038 needs. [OBS:knowledge/claims.jsonl]
- **Design.** Sample uniformly from the feasible configuration space at 5.155 and 5.762 GiB, with seeds and sampler frozen before scoring. Score each draw and the unchanged knapsack on the same fresh six-task items, kept disjoint from the final verdict items. [OBS:candidates/A.md] [OBS:candidates/B.md]
- **Reporting and capture.** Report per task and per budget, and capture generated tokens and logits, as the project directives require. [OBS:process/directives.md]
- **Hit counts with few draws are weak.** Under C-0038 a small sample can easily contain no winner. [INFER]
- **Cost is unknown until timed.** The only recorded throughput is about 105 A100 GPU-hours for 24 full verdict rows, about 4.4 A100 GPU-hours per row. A one-item timing smoke test must come first. [OBS:candidates/B.md] [OBS:reviews/R1.md]

## 2. Divergent (survived review)

**From A:**
- **Sampler validation.** Exact uniformity must be validated on a small, exhaustively enumerable space where early choices have unequal numbers of feasible completions. This catches a sampler that is locally uniform per layer but oversamples some complete configurations. [OBS:candidates/A.md]
- **Joint cluster resampling.** Source/query clusters are resampled within tasks jointly across all configurations and the shared knapsack. This separates "how many won on these exact items" from "how precisely these items resolve the differences". [OBS:candidates/A.md]
- **Simultaneous bounds.** A simultaneous two-budget statement must not reuse the unadjusted single-budget bound. Zero of 30 gives a one-sided 95% upper bound of 9.50% for one prespecified budget, but about 11.6% for both budgets under Bonferroni correction. [OBS:candidates/A.md]

**From B:**
- **Three-way framing, restated.** Reviewer 2 asked for the framing to be split along two axes. The population question has two rivals: common winners (C-0038) versus a far tail of at most 1% (new C-0046). The measurement question, whether item noise leaves the ranking unresolved, is handled by an item-precision gate that applies to either rival. [OBS:candidates/B.md] [OBS:reviews/R2.md]
- **Archived replay check.** Before any fresh scoring, the knapsack is rescored on 20 archived items and must match the stored outputs token for token. This exposes decoding or scoring drift. [OBS:candidates/B.md]
- **Smoke-test-then-shrink cost rule**, made deterministic in the preregistration. [OBS:candidates/B.md]
- **Same byte formula for every arm.** Every draw's memory is recomputed with the same byte formula as the knapsack. This links to C-0037, the memory-accounting claim. [OBS:candidates/B.md]
- **Optional s0le comparator.** s0le can be included on the same fresh items at known incremental cost, but only if its historical reference is recomputed with six-task weights. This is a side reading, not a C-0038 test. [OBS:reviews/R2.md]

## 3. Conflicts

| Conflict | Position A | Position B | Cheapest resolving action and cost |
|---|---|---|---|
| Whether a 0-GPU-hour archive analysis should come before any GPU sampling. | Go directly to the uniform sample; archived J-selected arms cannot measure uniform prevalence. | Run a random-effects signal-versus-noise decomposition of archived arms first, as a refutation screen. | Both reviews already judge the screen non-identifying, so it is dropped (Section 4). No further action is needed. |
| Whether 30 draws per budget fit the 64 GPU-hour cap. | Conditional; lock the size only if the projection fits. | Use about 6 draws per budget at an estimated 4.4 A100 GPU-hours per configuration, shrinking to 4. | Measure it. A one-item-per-task timing smoke test plus a small timing pilot costs about 1–3 A100 GPU-hours, and the locked ladder in the preregistration then picks the draw count. Reviewer 1 expects 62 runs to be infeasible; Reviewer 2 expects it may fit. Neither has a measurement. |

## 4. Dropped

| Item | Source | Reason from review |
|---|---|---|
| Normal-tail prevalence 1 − Φ(z) from five J-selected arms used as an "upper bound" to refute C-0038 | B, proposal 1 | Fatal per both reviews. Selection shrinks spread as well as raising the mean, so the direction of the bias is unknown. Calibration could also miss a whole family of winners. About five arms per budget give a very wide σ estimate. The normal tail is untested. The decomposition also conflicts with the directive "no additivity / decomposition analyses". |
| z-based decision rule in the uniform pilot with n = 6 | B, proposal 2 | Fatal per Reviewer 2 (the same z-to-prevalence conversion). Reviewer 1 also notes the z interval at n = 6 would span both thresholds. The pilot also misstated the miss probability: at 10% prevalence six draws miss with probability 0.9⁶ = 53.1%, not 47%. The hit-count design survives inside the merged experiment. |
| Fresh-item knapsack-minus-s0le gap as a test of C-0038's "noise" half | B, proposal 3 | Fatal per Reviewer 2: it changes items and task weighting together, and a reversal for one search pick says nothing about uniform prevalence. Off-scope per Reviewer 1, since it belongs to the main thread or T05 (C-0033, seed near-ties). Only the optional comparator with six-task-recomputed reference survives. |
| "Near-cap" memory band (memory ≥ b − one grid step) | B | "Grid step" is undefined for the joint W/KV/ThinK space and would change the population. C-0038 is stated over all feasible configurations (memory ≤ b), so the band is dropped and the hard cap alone defines feasibility. Each draw's memory is reported descriptively. |

## 5. Ranked shortlist

1. **E-new: uniform feasible sample versus knapsack on a frozen fresh six-task panel** (preregistered below; at most 64 A100 GPU-hours with an actual-spend stop). This is the only design that measures the quantity C-0038 and its tail rival C-0046 disagree about. It has a preregistered item-precision gate, so an inconclusive result is interpretable. [INFER]
2. **No second experiment for this thread.** Every other candidate design was dropped above for being non-identifying or off-scope.

## 6. Knowledge updates

The C-0046 falsifier is calibrated to the locked draw count n per budget. n is restricted to {15, 20, 30}, and draws are independent across budgets. If the true prevalence is 1% at each budget, the chance of k or more panel winners at **either** budget is:
- n = 15, k = 2: 1.92%
- n = 20, k = 2: 3.34%
- n = 30, k = 3: 0.66% (with k = 2 it would be 7.10%, above 5%)

These are binomial (large-population) values. When the finite population size N is known, the hypergeometric tail is used instead. For sampling without replacement it is no larger, so the binomial thresholds stay conservative. [INFER]

The C-0038 refutation event is zero panel winners at **both** budgets. If the prevalence is at least 10% at each budget, that has probability at most 0.9^(2n): 4.24% at n = 15, 1.48% at n = 20, 0.18% at n = 30. This bound applies to the **frozen panel** prevalence and assumes independent draws across budgets. A different fresh panel can change which configurations win. Extending the conclusion to fresh items in general requires the item-precision gate in the preregistration. [INFER]

```claims-jsonl
{"op":"update","id":"C-0038","predictions":["In a uniform sample without replacement of n feasible configurations per target budget (n locked to 15, 20 or 30 by the preregistered cost ladder, independent seeds per budget), scored against the unchanged knapsack on one frozen fresh six-task panel, at least one configuration at each of 5.155 and 5.762 GiB has an equal-weighted six-task mean paired difference from the knapsack of at least zero."],"falsified_by":"Zero panel winners at both 5.155 and 5.762 GiB on the frozen six-task panel (probability at most 0.9^(2n) if panel prevalence is at least 10% at each budget, e.g. 4.24% at n = 15), with the zero-at-both decision reproduced in at least 80% of joint cluster-bootstrap resamples; if that reproduction rate is below 80%, the result is recorded only as a fixed-panel observation and the hypothesis stays hypothesized.","notes":"Iteration 16 synthesis: the test samples the full feasible deployment space, a population distinct from the G-0091 search-archive witness test; the result cannot explain why the five calibration-selected historical arms lost."}
{"op":"add","id":"C-0046","kind":"hypothesis","title":"Knapsack sits in the far tail","statement":"At each of 5.155 and 5.762 GiB, at most 1% of uniformly sampled memory-feasible Qwen3-8B 16K configurations score at or above the knapsack baseline on fresh six-task items, so pool size alone cannot explain why calibration-selected configurations lose to the knapsack.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["In a uniform sample of n feasible configurations per target budget on one frozen fresh six-task panel, fewer than k(n) configurations at each budget have an equal-weighted six-task mean paired difference from the knapsack of at least zero, where k(15) = 2, k(20) = 2 and k(30) = 3."],"falsified_by":"At least k(n) panel winners at either 5.155 or 5.762 GiB (k(15) = 2, k(20) = 2, k(30) = 3; probability under 1% prevalence at each budget of 1.92%, 3.34% and 0.66% respectively), with that exceedance reproduced in at least 80% of joint cluster-bootstrap resamples.","source":"B"}
```

```graveyard-jsonl
{"claim_ids":[],"summary":"Proposal to bound the uniform-sample winner prevalence of Qwen3-8B 16K configurations by a normal-tail standardized gap between the knapsack and the five calibration-selected archived arms, estimated with a random-effects variance decomposition of archived verdict outputs.","reason":"Calibration selection both raises the mean and shrinks the spread of the archived arms, so the direction of the bias in the implied prevalence is unknown, about five arms per budget give a very wide spread estimate, the normal tail is untested, and the decomposition conflicts with the PI directive against decomposition analyses.","revive_if":"A verdict-scored uniform sample of feasible configurations exists that can validate the shape of the score distribution and the relation between selected-arm and uniform-sample spread."}
```

```concept
flowchart LR
  S["feasible W/KV/ThinK space, memory ≤ b"] --> U["uniform sampler, n per budget (changed)"]
  U --> C[sampled configs]
  K[knapsack baseline, unchanged] --> M
  C --> M[Qwen3-8B 16K, A100]
  P["frozen fresh six-task panel"] --> M
  M --> D[per-cluster paired differences]
  D --> W["panel-winner count per budget"]
  D --> G["joint cluster bootstrap: item-precision gate"]
```

~~~prereg
# Preregistration — E-new: Uniform feasible sample versus knapsack on a frozen fresh six-task panel

**In plain words.** We draw configurations uniformly at random from all compression allocations that fit under each of two memory budgets. We score them and the knapsack baseline on the same new items. Then we count how many match or beat the knapsack. If none do at either budget, the hypothesis that winners are common (at least 10%) is refuted for this panel. If several do, the hypothesis that the knapsack is an extreme outlier (at most 1%) is refuted. A bootstrap over item clusters tells us whether either conclusion would likely survive a different set of fresh items. This does not explain why the five historical calibration-selected configurations lost.

- Type: discriminative
- Target claims: C-0038 (at least 10% of feasible configurations are panel winners at each budget), C-0046 (at most 1% at each budget)
- Depends on: none
- Question: On a frozen fresh six-task panel, how many uniformly sampled memory-feasible configurations match or beat the knapsack at 5.155 and 5.762 GiB, and is that count robust to item resampling?

## Machine-readable predictions
```predictions
- claim: C-0038
  metric: panel_winners_max_over_budgets
  group: uniform_sample
  direction: above
  threshold: 0.5
  why: "Zero panel winners at both budgets (max below 0.5) would refute the at-least-10% hypothesis on this panel, an event of probability at most 0.9^(2n) under that hypothesis."
- claim: C-0046
  metric: c0046_exceedance_flag
  group: uniform_sample
  direction: below
  threshold: 0.5
  why: "The flag is 1 when either budget has at least k(n) panel winners (k = 2 for n = 15 or 20, k = 3 for n = 30), which has probability at most 3.34% if prevalence is at most 1% at each budget."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0038: at least 10% panel winners at each budget | At least one panel winner at each budget. The probability of zero at both is at most 0.9^(2n), e.g. 4.24% at n = 15. | Zero winners at both budgets becomes likely, e.g. 0.99^(2n) = 74% at n = 15 if the true prevalence is 1%. |
| C-0046: at most 1% panel winners at each budget | Fewer than k(n) winners at each budget, with probability at least 96.7%. | At least k(n) winners at some budget. At 10% prevalence this has probability 69.9% (n = 15), 84.7% (n = 20) or 83.1% (n = 30). |
| Measurement question: item noise leaves the ranking unresolved (applies to either claim) | The decision reached on the panel recurs in at least 80% of joint cluster-bootstrap resamples. | The decision recurs in fewer than 80% of resamples, and the fresh-item conclusion is inconclusive. |

## Design
- **Manipulated variable:** the configuration. Configurations are uniform draws without replacement from the feasible set at each budget, versus the unchanged knapsack.
- **Sampling frame (frozen before any scoring, in `frame.json`):**
  - *Legal choices.* Per-layer legal choices for weight bit-width, key/value-cache bit-width and ThinK key-channel pruning ratio, copied exactly from the stage-2 search's config schema.
  - *Canonical representation.* Choices that produce byte-identical deployed tensors map to one canonical value, so each distinct deployment is counted once.
  - *Feasibility.* memory ≤ b, using the same byte formula for every arm including the knapsack (C-0037). There is no lower memory band.
- **Sampler:** exact uniform sampling by counting.
  1. Integerize per-layer byte costs.
  2. Compute by dynamic programming over layers the number of feasible completions for every prefix and remaining budget. The total gives the population size N_b.
  3. Sample layer by layer with probability proportional to the completion counts.
  4. Reject and redraw a canonical duplicate (without replacement).
  5. Use one recorded seed per budget, with independent seeds across budgets. A separate seed is used for pilot draws, which are excluded from the counts.
- **Controlled variables:** model (Qwen3-8B), context length 16K (LONGBENCH_MAXLEN = 16384 where applicable), decoding settings, GPU type (A100-80GB only), panel items, and the scoring code.
- **Strongest simple baseline:** the knapsack (multiple-choice knapsack over FP16-referenced per-layer sensitivities), unchanged. Optional side comparator: s0le, added only if the cost ladder leaves room. Its historical reference must be recomputed with six-task weights, and it does not enter any decision.
- **Model / data:**
  - Clusters come from the verified fresh pools (json_kv 373, kilt_nq 792, kilt_triviaqa 756, kilt_hotpotqa 753, banking77 2375, clinic150 2392).
  - A frozen hash split keeps at least two-thirds of each task's fresh clusters reserved for the final verdict.
  - The panel takes m clusters per task, one item per cluster.
- **Seeds:** one sampling seed per budget for the main draw, plus one pilot seed. Scoring is deterministic. Robustness comes from n draws and B = 2000 bootstrap resamples.
- **Cost gate and locking:**
  1. *Smoke test.* Knapsack at 5.155 GiB on 1 item per task (directive).
  2. *Timing pilot.* The knapsack plus one pilot draw at each budget, on 10 clusters per task (4 runs). This measures c_load (GPU-hours per run for loading, setup and logit-capture overhead) and c_item (GPU-hours per item, including generation and logit capture).
  3. *Projection.* T(n, m) = spent_so_far + (2n + 2)·(c_load + 6m·c_item) + replay check.
  4. *Ladder.* Choose the first (n, m) in the order (30, 100), (20, 100), (15, 100), (15, 75), (15, 50) with T ≤ 56 GPU-hours. Add the s0le comparator only if T + 2 runs ≤ 56.
  5. *If nothing fits:* stop with outcome I-cost.
  6. *Lock.* Write n, m, the seeds, N_b and the panel cluster ids to `lock.json`, with its hash, before any main-sample scoring.
  7. *Actual-spend stop.* Track GPU-hours from the job wrapper's own records. Launch no new job once cumulative spend reaches 60. Any experiment incomplete at 64 is outcome I.
- **Capture for every scored configuration (all draws, knapsack, optional s0le):** item id, cluster id, task, per-item score, generated tokens, the top-20 logits at the first answer/decision token, and the configuration's memory in bytes.
- **Known-answer / sanity tests:**
  1. *Sampler uniformity.* On an enumerable toy space (e.g. 4 layers with unequal completion counts per first choice), 10⁵ draws must match the exact uniform distribution (chi-square p > 0.01). Each first-choice frequency must also match its completion-count share.
  2. *Self-comparison.* Scoring the knapsack output file against itself must give every task difference and every bootstrap difference exactly zero, and count as a match.
  3. *Archived replay.* The knapsack rescored on 20 archived items must match the stored tokens token for token.
  4. *Planted effect.* A +2-point shift planted in one synthetic configuration's per-cluster scores must be recovered inside its bootstrap interval.

  Any failure gives outcome I.

## Metrics
- **Primary:** W_b, the number of panel winners at each budget b. A panel winner has an equal-weighted mean of the six per-task paired differences from the knapsack of at least 0.
  - `panel_winners_max_over_budgets` = max(W_5.155, W_5.762).
  - `c0046_exceedance_flag` = 1 if any W_b ≥ k(n).
- **Item-precision gate:** per-cluster scores for all configurations are kept. Each of B = 2000 resamples draws clusters with replacement within each task, applies the same draw to every configuration and the knapsack, and recomputes every difference and every W_b.
  - A configuration is **near zero** if its 95% bootstrap interval for the mean paired difference covers 0.
  - For each claim, the **reproduction rate** is the fraction of resamples reaching the same decision as the observed panel. This uses the C-0038 zero-at-both event and the C-0046 exceedance event, both computed with the locked n and k.
  - A rate of at least 80% means the decision transfers to fresh items. Below 80%, the fresh-item conclusion is inconclusive.
- **Secondary:**
  - per-task and per-budget difference distributions, and the number of near-zero configurations;
  - exact finite-population upper and lower prevalence bounds using N_b: one-sided 95% per budget, and Bonferroni 97.5% for simultaneous statements;
  - each draw's memory relative to b (descriptive only);
  - optional s0le difference.
- **Token/logit qualification:** for every panel winner and the nearest miss at each budget, compute the share of the net item gain over the knapsack that comes from items where the knapsack's output is a format failure but the configuration's output is not. Format failures are empty output, hitting the max-token limit, a non-label answer on banking77/clinic150, or an invalid key format on json_kv. If that share is at least 50%, the winner is reported as "format-driven". It is still counted, but the score-based interpretation is flagged. On banking77 and clinic150, also report the decision-token logit margin (chosen label minus runner-up) on the items that are won and lost.

## Decision rule (outcome → next action)
The rules are checked in order, and each claim gets its own outcome. A sanity failure or a cost/spend stop gives outcome I for both claims, and no status changes. The item-precision gate takes precedence over the panel counts: a claim's status changes only if its decision's reproduction rate is at least 80%. Otherwise the panel counts are recorded as fixed-panel observations and the claim stays hypothesized.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| C-0038: W = 0 at both budgets, reproduction ≥ 80% | Winners are rarer than 10% at at least one budget, on this panel and robustly to item resampling. | C-0038 → refuted (evidence: this experiment). | S8. Charter §8 kill check: this counts as "no knapsack-beating config" only together with the mechanism condition. |
| C-0038: W = 0 at both budgets, reproduction < 80% | Zero on this panel, but not robust to items. | C-0038 stays hypothesized. Fixed-panel observation recorded. | S8. Next: new item panel for the same locked configurations. |
| C-0038: W ≥ 1 at either budget (any reproduction rate) | Not refuted. W ≥ 1 at both budgets shows panel matches exist without establishing 10% prevalence. | C-0038 stays hypothesized, with notes giving the per-budget prevalence intervals. It is supported only if the simultaneous 97.5% lower bounds reach 10% at both budgets with reproduction ≥ 80%. | S8. |
| C-0046: W_b ≥ k(n) at either budget, reproduction ≥ 80% | The knapsack is not in a ≤1% tail at that budget. | C-0046 → refuted. | S8. A thread for searching more widely becomes worth proposing. |
| C-0046: W_b ≥ k(n) at either budget, reproduction < 80% | Exceedance on this panel only. | C-0046 stays hypothesized. Fixed-panel observation recorded. | S8. |
| C-0046: W_b < k(n) at both budgets | Consistent with a far tail, but this cannot support C-0046 by itself, because the result is also likely at prevalence between 1% and 10%. | C-0046 stays hypothesized, with notes giving the upper bounds. | S8. |

Mixed counts (e.g. two winners at one budget and none at the other) are resolved by applying the C-0038 rows and the C-0046 rows independently. For example, W = (2, 0) at n = 15 leaves C-0038 hypothesized, because not both counts are zero. The same result refutes C-0046 if reproduction is at least 80%.

## Budget
- Max GPU-hours: 64 A100-80GB GPU-hours, including smoke test, timing pilot, replay check, main runs and optional s0le. The projection must be ≤ 56, no new launches happen at ≥ 60 actual, and 64 is a hard stop.
- Max wall-clock: 48 hours (parallel A100 jobs).

## Pseudocode
```
frame = freeze_frame(stage2_schema, canonicalize, byte_formula)          # frame.json
assert toy_uniformity_test(sampler) and self_compare_zero() and replay_20_items_match()
smoke(knapsack, b=5.155, items=1 per task)
c_load, c_item = timing_pilot(knapsack + pilot_draw(seed_pilot) per budget, m=10)
n, m = first_fit([(30,100),(20,100),(15,100),(15,75),(15,50)], T<=56) or stop("I-cost")
panel = hash_split(fresh_clusters, reserve>=2/3)[:m per task]; write lock.json
for b in (5.155, 5.762):
    N_b = dp_count(frame, b); configs_b = uniform_without_replacement(frame, b, n, seed_b)
    for cfg in configs_b + [knapsack]: run(cfg, panel) -> per-item score, tokens, top20 logits, cluster id
    D[cfg][task][cluster] = score(cfg) - score(knapsack)          # keep per-cluster, not scalars
    W_b = #{cfg : mean_task(mean_cluster(D[cfg][task])) >= 0}
for r in 1..2000: resample clusters within task (shared across cfgs) -> W_b^r, decisions^r
reproduction[claim] = mean(decision^r == decision_observed)
report per task/budget, bounds via hypergeometric(N_b), format-failure shares, logit margins
stop launching if spent >= 60
```
~~~

```brief
**What changed.** The common-winners question now has a single test that can be run, aimed against a named rival: the knapsack sits in a far tail of 1% or less, recorded as C-0046. Nothing has been measured yet.

**Question.** Are configurations that match or beat the knapsack common (at least 10%, C-0038) or very rare (1% or less), among all compression allocations that fit the 5.155 and 5.762 gibibyte budgets?

**Result.** One experiment. Draw 15, 20 or 30 configurations uniformly at random per budget, using an exactly uniform sampler. Score them and the unchanged knapsack on the same frozen fresh six-task panel. Count the winners. A cluster bootstrap checks whether the conclusion would hold on other items. This tests a different population from the shelved archive witness test (G-0091). It cannot explain why the five historical calibration-selected configurations lost.

**Why we think so.** Reasoning only. On this fixed panel, finding no winner at either budget would be unlikely if 10% were winners: 4.24% or less with 15 draws per budget.

**What would prove it wrong.** C-0038 is refuted on the panel if there are no winners at either budget. C-0046 is refuted if there are two or more winners at either budget (three or more if 30 draws). Either verdict carries over to fresh items only if at least 80% of item resamples agree.

**Disagreements.** One model wanted a free archive analysis first. Both reviews found that it cannot bound the prevalence, so it was dropped. Whether the experiment fits the cap is still disputed.

**Next.** Feasibility is pending the timing test and the item-precision check: a smoke test and timing pilot of about 1–3 A100 GPU-hours, then a locked run of at most 64.
```

**Parking lot:** none.