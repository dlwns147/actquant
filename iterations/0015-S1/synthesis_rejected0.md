The archived Qwen3-8B benchmark gives the knapsack allocator a lead over `s0le`, the configuration selected by the project’s prose-fidelity search, of **0.87 and 1.06 macro-score points at 5.155 and 5.762 GiB**, respectively. These are paired historical contrasts, with no new runs this iteration. [OBS:CHARTER.md] The cheapest next measurement is to recount the bytes and re-score the same answers under both benchmark panels. In parallel, two independently interpretable GPU probes can test whether error along answer-separating directions or answer stability across shuffles tracks the historical winners. Confidence is high that the archive checks address the stated comparison, while the ability of the GPU probes to distinguish mechanisms depends on how often their predictions disagree. [INFER]

## Convergent

- **Check the comparison before interpreting the score gap.** Both candidates retain the intact knapsack and `s0le` configurations and call for a CPU-only memory check. Both also propose measuring how much of the gap survives a change from the historical eight-family benchmark to six equally weighted tasks. C-0037 asks whether memory miscounting inflates the advantage. C-0036 asks whether the six-task subset **preserves** the eight-family contrast’s sign at each of ten budgets. Reweighting historical answers can answer the historical question. Performance on fresh questions requires fresh outputs. [OBS:knowledge/claims.jsonl] [INFER]
- **Measure where the gap occurs before attributing it to retrieval.** Both candidates retain the weighted contribution from `json_kv`, the key–value retrieval task. The archived per-task table identifies TREC question classification gains of 7.9 score points at 5.155 GiB on fine labels and 9.7 points at 5.762 GiB on coarse labels. The conspicuous `json_kv` gain of 19 points occurs at 4.548 GiB. These are historical knapsack-minus-`s0le` task contrasts. They motivate including classification in a mechanism probe and measuring retrieval’s contribution at each target. [OBS:knowledge/graveyard.jsonl] [OBS:CHARTER.md]
- **Use two measurements on common synthetic decisions.** C-0039 predicts that the knapsack perturbs the directions separating an answer from its competitors less than `s0le`, despite larger total hidden-state error at both targets. C-0042 predicts that an arm’s agreement with its own answers after an answer-preserving shuffle tracks the archived winner at four budgets. Both mechanisms can hold. Shared prompts allow a sharper comparison on examples where the measurements favor opposite arms. Correctness must be scored separately because a consistently wrong answer also counts as stable. [OBS:knowledge/claims.jsonl] [INFER]
- **Require evidence of a stop decision.** C-0045, the parked hypothesis that greedy decoding stops after a correct proper prefix, has a checkable archive prerequisite. A decoded substring is compatible with both model termination and a generation-length limit. Only aligned stop-decision evidence can qualify an event for attribution. [OBS:knowledge/claims.jsonl] [INFER]

## Divergent

| Source | Contribution retained |
|---|---|
| A | Extract both arms’ exclusive wins, meaning items answered correctly by exactly one arm. For C-0041, the hypothesis that compression corrects errors made by the uncompressed 16-bit floating-point reference (FP16), report the FP16-wrong **count, fraction and weighted score contribution** together. A larger win set can increase the count while decreasing the fraction. Thread T09, which owns reference-error correction, receives the extraction and decides the claim. [OBS:candidates/A.md] [OBS:knowledge/claims.jsonl] |
| A | Label exclusive losses as suffix-copy errors, valid wrong labels, bare “unanswerable” responses, restarts or other errors. For confirmed stops, report the end-of-sequence logit minus the required next-token logit and the **net paired exact-match points** attributable to stops. Compare points with points at each target. [OBS:candidates/A.md] [OBS:reviews/R2.md] |
| B | Audit all archived target-budget comparators in integer bytes, including partial packing groups, metadata, padding, shared storage and pruning masks. Separate three findings that have different implications: whether bytes were wrong, whether an arm was eligible, and whether the error could favor the knapsack. [OBS:candidates/B.md] [OBS:reviews/R2.md] |
| B | Re-score all ten budgets and jointly resample unique question clusters across arms, panels and budgets. A shared TREC question receives one draw carried into both coarse and fine scoring with its original weights. This estimates uncertainty in the **change** in contrast under reweighting. [OBS:candidates/B.md] [OBS:process/directives.md] |
| A, B | A contributes classification and in-context learning prompts, four shuffles and nonzero projection fixtures. B contributes a small timing pilot, a common FP16 competitor set, post-normalization hidden states and prompt-level analysis of disagreements. Use both sets of controls. [OBS:candidates/A.md] [OBS:candidates/B.md] |
| A | Retain a conditional design for C-0043, where two distinct keys retrieve the same record, and C-0044, where the model retrieves a superseded value. Exchange payloads, include pairs with a shared prefix and different suffixes, counterbalance positions, reverse update order and query an unchanged key. A collision follows record identity across payload swaps. An obsolete-value error follows whichever payload is superseded. A position preference follows the slot. Scripted record and position selectors give known answers for the analysis. [OBS:candidates/A.md] [OBS:reviews/R2.md] |

## Conflicts

| Disagreement | Cheapest resolving action and cost |
|---|---|
| A ranks the broader archive decomposition first. B ranks the byte recount first because a changed eligibility decision could invalidate a target comparison. | Run both CPU reads together and report eligibility alongside each score. The archive decomposition is estimated at 1–2 CPU-hours. The recount adds manifest-reading time of unknown duration and uses 0 GPU-hours. Neither candidate measured the probability of a consequential packing error. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER] |
| A’s table treats a sign flip as support for C-0036. B treats preservation as the prediction. | Reading the registered question settles the definition at 0 GPU-hours. The empirical answer still requires the ten-budget paired re-score. A target flip with a resolved change in contrast is the registered falsifier. [OBS:knowledge/claims.jsonl] |
| A proposes about 200 classification or in-context prompts with four shuffles. B proposes 32 long-context retrieval prompts with two orders. The former costs more, while the latter could miss the classification decisions that carry the target gain. | Freeze a classification-inclusive prompt manifest before reading probe outputs. Time one prompt, then report the number of informative disagreements after the first 32. The candidates’ unmeasured L40S estimates are 2–4 GPU-hours for the small pilot and 4–8 for the larger **combined** run. A sparse pilot leaves comparative power unresolved. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER] |
| A would trace retrieval errors if `json_kv` matters at the targets. B stops after reporting the task contribution. | Obtain the signed contribution and paired interval at each target at 0 GPU-hours. If the upper bound is below the target gap, report how much of the gap retrieval could still explain. No numerical threshold for a worthwhile *partial* explanation was agreed. Require that threshold and a comparison against the earlier retrieval failures before committing the estimated 3–5 GPU-hours. [OBS:reviews/R1.md] [OBS:reviews/R2.md] [INFER] |

## Dropped

- **The four-budget panel verdict and automatic support from a flip.** They reverse the registered question and omit six budgets. A contrast near zero, an uncertain flip and a resolved change in magnitude have different interpretations. [OBS:knowledge/claims.jsonl] [OBS:reviews/R2.md]
- **A nominal probability of 1/16 for four matching signs.** No null model establishes independent, equally likely signs across budgets sharing prompts and selection procedures. The two control winners are winners by historical point estimate. At 4.548 GiB the interval includes zero. [OBS:CHARTER.md] [OBS:reviews/R2.md]
- **A four-budget falsifier for decision-subspace error.** C-0039 registers a prediction at the two target budgets. Only the shuffle hypothesis registers the two-opposite-sign rule across four budgets. The isotropic projection fixture must use measured rank divided by hidden dimension. Five competitor vectors can span five dimensions. [OBS:knowledge/claims.jsonl] [OBS:reviews/R1.md]
- **Decisions from incomplete or ambiguous records.** Missing FP16 outputs preclude a negative verdict across all non-TREC families. Missing stop-position evidence precludes attributing a truncated answer to greedy stopping. A higher FP16-wrong fraction alone is insufficient for the full reference-error prediction. [OBS:knowledge/claims.jsonl] [OBS:reviews/R2.md]
- **A 50/50 greedy split for identical keys, and immediate revival of old retrieval work.** A deterministic first-position selector is a counterexample to the proposed fixture. G-0065, the earlier synthetic retrieval score, and G-0083, the withdrawn expected-retrieval-flips proposal, have no demonstrated revival evidence here. G-0137, the earlier format-failure explanation, also stays closed pending qualifying stop evidence. [OBS:knowledge/graveyard.jsonl] [OBS:reviews/R2.md]
- **An existence or adoption verdict from these diagnostics.** C-0011 asks whether an independently generated feasible configuration can beat both grid and knapsack. Explaining why one selected arm loses leaves that question open. The uniform feasible-sample experiment belongs to T07, the candidate-prevalence thread. T08 owns module precision thresholds. Historical sign agreement can justify prospective replication only. [OBS:knowledge/claims.jsonl] [OBS:PROMPT.md]

## Ranked shortlist

1. **Archive eligibility and panel decomposition.** One CPU analysis can find an ineligible winner, identify a panel-dependent sign, bound retrieval’s contribution, and supply the reference-error and stopping analyses wherever the records permit. This gives it the highest expected information per GPU-hour. [INFER]
2. **Decision-subspace error on matched prefixes.** This directly tests whether the part of compression error that changes competing answer logits orders the intact arms differently from total error. The two targets suffice for the primary prediction. [INFER]
3. **Reference-free answer stability.** This independently tests a four-budget prediction and, on the shared synthetic prompts, reveals whether stability or projected error better identifies the correct arm when they disagree. The split into two GPU preregistrations preserves independent decisions and allows reuse of matching forward passes. [INFER]

## Knowledge updates

No new measurements, verified citations, claim-status changes or graveyard entries arise from this synthesis. The three preregistrations below are proposed tests. The wall-clock limits, generator seeds and operational definitions specified below are design choices. GPU throughput remains unmeasured. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]

```concept
flowchart LR
  A[Archived intact configurations] --> M["Memory recount (changed)"]
  A --> O[Paired historical answers]
  O --> W["Panel weights (changed)"]
  W --> D[Score and task contributions]
  P[Shared synthetic prompt] --> S["Demonstration order (changed)"]
  S --> H[Answer-position hidden state]
  H --> U["Error projection (changed)"]
  S --> T[Greedy answer]
  T --> C[Stability and correctness]
  U --> X[Discordant prompt analysis]
  C --> X
```

~~~prereg
# Preregistration — Memory eligibility and historical panel composition

**In plain words.** Recount the memory used by the archived configurations and score the same stored answers twice. This separates a change in who qualifies at a budget from a change in who wins when tasks receive different weights. [INFER]

- Type: diagnostic
- Target claims: C-0037 (memory miscounting) and C-0036 (historical panel sign preservation).
- Depends on: none
- Question: Are the archived target winners feasible, and at which budgets does the six-task panel preserve the historical ordering?

## Machine-readable predictions

```predictions
- claim: C-0037
  metric: largest_eligibility_or_order_changing_byte_discrepancy_over_budget
  group: target_comparators
  direction: above
  threshold: 0.005
  why: "A discrepancy above half a percent of budget that changes feasibility or memory ordering meets the numerical accounting prediction."
- claim: C-0036
  metric: number_of_budgets_with_matching_contrast_sign
  group: ten_historical_budgets
  direction: above
  threshold: 9
  why: "Ten matching signs answer the descriptive ten-budget question affirmatively."
```

## Hypotheses under test & predictions

| Explanation | Predicted observation | Alternative |
|---|---|---|
| Memory miscounting inflates the advantage. | A consequential discrepancy favors the knapsack’s reported comparison. | All discrepancies are within 0.5% of budget and all eligibility decisions and orderings survive. |
| Panel sign preservation holds. | Signs agree across the ten archived budgets, and both target intervals for the change include zero. | A target sign flips and its paired interval for the change excludes zero. |

## Design

- Manipulated variables: the accounting calculation and the panel weights. Hold configurations, context length, questions, outputs and task scorers fixed.
- Baselines: the original unrounded byte budgets and the official historical eight-family macro. Use all archived target comparators for memory and matched knapsack–`s0le` outputs for scoring.
- Data: use archived serialization and cache manifests, HELMET-200 and LongBench-16K outputs, and aligned saved token/logit records. Inventory prompt hashes, scoring versions, FP16 coverage, stop evidence and required metadata before estimating effects.
- Recount packed weights, scales, zero points, key/value cache codes and metadata at the declared 16K length, pruning masks and padding. Count shared storage once. Compare integer bytes before rounding. For a complete audit with no eligibility or order change, the first prediction metric is zero. Missing fields produce a missing metric.
- Reproduce all ten archived scores where pairs exist. The six equal-weight tasks are `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `banking77` and `clinic150`. Use one cluster draw jointly across arms, panels and budgets, preserving original task weights and shared question identities.
- Seeds: the recount and point estimates are deterministic. Use seeds 15, 16 and 17 for independent bootstrap batches, pooling 3,000 draws per batch for paired 95% intervals.
- Known-answer tests: hand-count an odd number of packed 4-bit codes, a partial group and a padded mask. Check feasibility at the exact count and one byte below it. Identical panel weights must give zero change on every draw. Reproduce archived contrasts at published precision: −1.31, +0.87, −0.74 and +1.06 macro points at 4.548, 5.155, 5.357 and 5.762 GiB, respectively. On the corresponding archived TREC coarse slice, check accuracy of 0.789 for the knapsack and 0.680 for FP16. A planted greedy stop after a correct prefix must count, and an otherwise identical length cutoff must not. [OBS:CHARTER.md] [INFER]

## Metrics

Primary outputs are per-arm byte discrepancies, eligibility and memory order, both panel contrasts, their signs, and the paired interval for their difference at every budget. Report zeros and missing pairs explicitly. Secondary outputs are each task’s weighted contribution and the typed exclusive losses. For each arm, family and target, hand T09 the count, fraction and contribution of FP16-wrong exclusive wins, with denominators and missing coverage. The full reference-error prediction requires all three differences in the predicted direction in a family beyond TREC coarse at both targets. [OBS:knowledge/claims.jsonl]

Count a stop only after a correct proper token prefix with an observed greedy end-of-sequence decision and aligned logits for end-of-sequence and the required next token. Report the logit difference and the two arms’ net paired loss in exact-match points with its interval. Report the share of the same-slice deficit only for a positive deficit. [INFER]

## Decision rule

| Outcome | Interpretation and action after audit |
|---|---|
| Discrepancy above 0.5% changes eligibility or ordering. | Record the accounting error and direction. Withdraw the equal-budget interpretation for an over-budget knapsack winner. A reversal between feasible arms establishes no score attribution. An error favoring `s0le` leaves inflation of the knapsack advantage unresolved. |
| Every discrepancy is within 0.5% and decisions and ordering are unchanged. | Apply the registered memory falsifier after audit. Partial criteria or missing metadata leave the claim unresolved. |
| Signs agree and both target change intervals include zero. | Record the observed sign agreement, reporting each of ten budgets. The intervals leave magnitude equivalence unresolved. |
| A target flips and its change interval excludes zero. | Record failure of historical target portability. For uncertain flips, ties, or retained signs with resolved magnitude changes, report direction and magnitude separately. |
| Retrieval contributes little, or confirmed stops cannot cover the deficit. | Report the upper bound in score points for each mechanism and target. Keep the collision experiment conditional. Keep the stopping hypothesis parked absent positive stop-decision evidence. A bound below the whole deficit excludes complete attribution but can leave a partial contribution. |
| A fixture, alignment or coverage check fails. | Mark the affected endpoint inconclusive. Preserve independent validated endpoints. Missing non-TREC coverage precludes a general negative reference-error conclusion. |

Next stage is execution and audit. Historical reweighting does not consume fresh verdict items. [INFER]

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 4 hours on CPU. The decomposition estimate is 1–2 CPU-hours before manifest reconciliation. [INFER]

## Pseudocode

```
inventory_and_align_manifests_outputs_and_clusters()
verify_hand_count_boundary_weights_scores_and_stop_fixtures()
recount_target_comparators_in_integer_bytes()
for budget in historical_budgets:
    score_identical_pairs_under_both_panels(budget)
jointly_bootstrap_unique_questions()
report_memory_direction_task_contributions_and_coverage()
export_exclusive_win_and_confirmed_stop_summaries()
```
~~~

~~~prereg
# Preregistration — Error along answer-separating directions

**In plain words.** A configuration can move the final hidden state substantially while barely changing the logit differences that decide its answer. The test asks whether that happens for the knapsack at both budgets where it leads on the archived benchmark. [INFER]

- Type: discriminative
- Target claims: C-0039 (smaller answer-subspace error despite larger total error).
- Depends on: none
- Question: At both targets, does the knapsack have lower projected error and higher orthogonal and total error than `s0le`?

## Machine-readable predictions

```predictions
- claim: C-0039
  metric: maximum_target_mean_projected_energy_delta
  group: knapsack_minus_s0le
  direction: below
  threshold: 0
  why: "A negative maximum requires lower projected error at both target budgets."
- claim: C-0039
  metric: minimum_target_mean_orthogonal_energy_delta
  group: knapsack_minus_s0le
  direction: above
  threshold: 0
  why: "A positive minimum requires higher orthogonal error at both targets."
- claim: C-0039
  metric: minimum_target_mean_total_energy_delta
  group: knapsack_minus_s0le
  direction: above
  threshold: 0
  why: "A positive minimum establishes the predicted reversal relative to total error."
```

## Hypotheses under test & predictions

| Explanation | Predicted observation | Contrary observation |
|---|---|---|
| Answer-separating directions matter differently from total error. | The knapsack has lower projected energy despite higher total and orthogonal energy at both targets. | Projected error favors `s0le` at a target or follows the total-error ordering there. |
| Total error captures the relevant ordering. | Projected and total energy favor the same arm. | Their orderings reverse at both targets. |

## Design

- Manipulated variable: project post-normalization answer-position error onto the span of five answer-minus-competitor output-weight vectors. Compare with the unprojected squared norm on the identical prefix.
- Model and baseline: intact Qwen3-8B arms at 5.155 and 5.762 GiB, with one shared FP16 reference per prompt order. The 4.548 and 5.357 GiB controls are secondary where shared outputs permit.
- Data and seeds: freeze up to 200 independent benchmark-free prose prompts with single-token answers, balanced across synthetic in-context classification and unique-key retrieval. Use generator seeds 15, 16 and 17, balanced across families. Include classification because historical TREC carries target gains. Freeze four answer-preserving orders and use the same manifest for the stability test. Time one prompt first, then process a family- and seed-balanced 32-prompt pilot before extending within the cap.
- Teacher-force the common prefix. Select the five highest-logit non-answer competitors from FP16 once per prompt order for both arms. Compute an orthonormal basis for the actual span. Average energies over orders before comparing arms.
- Known-answer tests: FP16 versus itself gives zero error. A planted nonzero perturbation inside the span recovers its full energy. For isotropic perturbations, the mean projected fraction must agree, within Monte Carlo uncertainty, with measured rank divided by hidden dimension. Check that projected plus orthogonal energy recovers total energy. [INFER]

## Metrics

Report mean projected, orthogonal and total squared energy by arm, target, seed and prompt family, with paired 95% intervals resampling independent prompts. Report ties. For shared outputs where stability and projection prefer opposite arms, compare each arm’s fraction of orders answered correctly and report the paired difference, interval, number of discordant prompts and number with unequal correctness. [INFER]

## Decision rule

| Outcome | Interpretation and next stage |
|---|---|
| All three primary directions hold at both targets. | Retain the hypothesis for independent prospective replication. Report whether paired intervals resolve the directions. |
| Projected error ranks the knapsack worse at either target, or consistently tracks total error there. | Record the registered contrary result, with uncertainty, for audit. Control signs cannot falsify this hypothesis. |
| A direction ties, is poorly resolved, or a fixture fails. | Leave the mechanism unresolved. Sparse shared disagreements leave comparative explanatory power unresolved even if aggregate signs match. |

## Budget

- Max GPU-hours: 8 on an L40S, with a 2–4 GPU-hour pilot estimate shared with the stability workload where forward passes match.
- Max wall-clock: 8 execution hours. Record measured throughput, peak memory and achieved sample size. The 4–8 GPU-hour estimate for the larger joint probe is provisional. [INFER]

## Pseudocode

```
freeze_shared_manifest_and_check_projection_fixtures()
for prompt_order in balanced_manifest:
    reference, competitors = fp16_decision_state_and_competitors(prompt_order)
    for arm in intact_arms:
        measure_projected_orthogonal_and_total_energy(arm, reference, competitors)
average_orders_within_prompt_and_compare_targets()
join_available_shared_correctness_and_stability_outputs()
```
~~~

~~~prereg
# Preregistration — Answer stability under answer-preserving shuffles

**In plain words.** Reorder demonstrations or documents while keeping their contents and the correct answer fixed. Check whether the compressed configuration that more often repeats its answer is also the historical winner, and count how often repeated answers are wrong. [INFER]

- Type: discriminative
- Target claims: C-0042 (reference-free answer stability tracks the historical winner).
- Depends on: none
- Question: Does shuffle agreement favor the knapsack at both targets and `s0le` at both controls?

## Machine-readable predictions

```predictions
- claim: C-0042
  metric: minimum_target_shuffle_agreement_delta
  group: knapsack_minus_s0le
  direction: above
  threshold: 0
  why: "A positive minimum means that the knapsack is more stable at both winning budgets."
- claim: C-0042
  metric: maximum_control_shuffle_agreement_delta
  group: knapsack_minus_s0le
  direction: below
  threshold: 0
  why: "A negative maximum means that s0le is more stable at both control budgets."
```

## Hypotheses under test & predictions

| Explanation | Predicted observation | Contrary observation |
|---|---|---|
| Stability tracks the historical winner. | Both target differences are positive and both control differences are negative. | At least two signs oppose historical point estimates, or every arm’s agreement exceeds 0.98. |
| Stability is uninformative about correct decisions. | Stable wrong answers, ties or ceiling effects leave little separation. | Where diagnostics disagree, the more stable arm has a resolved advantage in correctness across orders. |

## Design

- Manipulated variable: demonstration or document order. Hold the answer, tokens within records, prefix format, greedy decoding settings and intact configurations fixed.
- Model, data and seeds: Qwen3-8B knapsack and `s0le` at 4.548, 5.155, 5.357 and 5.762 GiB. Use the frozen classification and retrieval generator with seeds 15, 16 and 17, four orders and single-token gold answers. Use a balanced 32-prompt pilot and extend to at most 200 independent prompts within the cap. The shuffle score uses only each arm’s generated tokens.
- Strongest simple comparisons: correctness on the canonical order and mean correctness across orders. Use projected error on overlapping prompts as a secondary comparison available from the independent geometry test.
- Known-answer tests: deterministic repeat of an identical order must return the same token. A fixture supplying one constant wrong token across all orders must have agreement one and correctness zero. Verify that shuffling preserves the answer recorded by the generator. [INFER]

## Metrics

For each prompt, calculate the fraction of unordered order-pairs with identical answers and the fraction of orders answered correctly. Average each over independent prompts. Report paired prompt-level 95% intervals, per-family results, stable wrong answers, ties and all four budget signs. On overlapping diagnostics, compare correctness fractions on discordant prompts, retaining correctness ties. This scores an unstable arm that is sometimes correct without an arbitrary choice of order. [INFER]

## Decision rule

| Outcome | Interpretation and next stage |
|---|---|
| All four signs match and the ceiling falsifier is absent. | Retain for independent prospective replication, with uncertainty at each budget. Four signs supply no calibrated chance probability. |
| At least two signs oppose the archived point estimates, or every arm exceeds 0.98 agreement. | Record the registered falsifier for audit. The latter outcome makes the score uninformative among these arms. |
| One sign opposes, signs tie, or intervals are wide. | Report partial agreement and leave the mechanism unresolved. |
| Both diagnostics survive, but discordant prompts are scarce or correctness differences are unresolved. | Retain both individual findings and leave their comparative explanatory power open. |

## Budget

- Max GPU-hours: 8 on an L40S. Reuse matching generations from the geometry run and charge each forward pass once. Independent execution permits a conservative combined ceiling of 16 GPU-hours.
- Max wall-clock: 8 execution hours. Smoke-test time and memory first. If the cap is reached, report completed balanced batches and the remaining uncertainty. [INFER]

## Pseudocode

```
freeze_shared_manifest_and_verify_answer_invariance()
for budget, arm, prompt in balanced_manifest:
    answers = obtain_greedy_answers_for_frozen_orders(budget, arm, prompt)
    record_pairwise_agreement_and_fraction_correct(answers, prompt.gold)
compare_arms_with_joint_prompt_resampling()
report_budget_signs_ceiling_and_stable_wrong_answers()
compare_correctness_on_available_discordant_prompts()
```
~~~

~~~brief
**What changed.** We now have separate tests for whether the historical comparison was fair, whether its winner depends on the tasks included, and whether either of two decision measurements explains its ordering.

**Question.** Why does the knapsack allocator beat the prose-fidelity search pick by 0.87 and 1.06 historical benchmark points at memory limits of 5.155 and 5.762 GiB?

**Result.** First, recount each configuration’s bytes and re-score identical answers under both benchmark panels. Then test two predictions on synthetic classification and retrieval prompts. One predicts that the knapsack changes the directions separating competing answers less, despite changing the model’s overall internal state more. The other predicts that the historical winner repeats its answer more often when demonstrations or documents are shuffled. When these measurements disagree, compare which configuration actually answers correctly.

**Why we think so.** The score gaps are archived observations. The explanations are reasoning only. We do not yet know whether either mechanism predicts correct answers.

**What would prove it wrong.** An over-budget winner invalidates that equal-memory comparison. A statistically resolved target sign flip defeats panel portability. Wrong projected-error ordering at either target challenges the first mechanism. Two opposite stability signs, or agreement above 98% for every arm, defeat the second.

**Disagreements.** The models prioritized different archive checks and proposed different prompt counts. The combined archive pass and a timed pilot address both differences.

**Next.** The archive checks use zero GPU-hours. The larger shared GPU probe is estimated at 4–8 GPU-hours, pending measured throughput.
~~~