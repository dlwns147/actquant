# Synthesis — Iteration 10, Stage S1 (Diagnose), Thread T06: does key-cache precision predict retrieval loss? (C-0034)

## Summary
Both candidates propose the same first step, and it needs no GPU time. The step checks whether the existing knapsack-independent configurations differ enough in key-cache (K) bit-width for C-0034 to be testable. C-0034 is the hypothesis that, among intact configurations at equal memory, lower attention-key precision predicts greater long-context retrieval loss. If the variation is there, the step then asks whether key bits predict stored json_kv retrieval accuracy better than weight bits do. Candidate B builds the cleaner identification design: it counts pairs of configurations where key and weight precision rank them in opposite orders, plants a known answer, and holds out whole configurations. Candidate A brings in the prior causal evidence that K carried little of the measured gaps, plus a 16K→32K follow-up. One review judged two of A's decision rules fatal, because they could kill the claim using a statistic other than its registered falsifier. The merged top experiment therefore uses B's design with A's archive-coverage audit added. Confidence that C-0034 survives is low to moderate, and this rests on reasoning from prior swaps, not on a test.

## 1. Convergent (both candidates)
- **Cost and form.** The first diagnostic should be a 0 GPU-h, CPU-only analysis of stored `archs.csv` configurations and stored json_kv outputs for the knapsack-independent arms at 5.155 and 5.762 GiB on Qwen3-8B at 16K context [OBS:CHARTER.md] [INFER]. The knapsack-derived configurations stay out of every fit [OBS:candidates/A.md] [OBS:candidates/B.md].
- **Precondition.** A null result means something only if key bits vary enough within each budget, and that variation has to be audited before any retrieval outcome is read [OBS:knowledge/claims.jsonl] [INFER].
- **Covariates.** Weight precision is the competing predictor, so value bits, group size, pruning ratio and actual memory must be recorded for every configuration [INFER].
- **Falsifier.** Resolved opposite K-bit slope signs at the two budgets, with adequate variation, would meet C-0034's own falsifier [OBS:knowledge/claims.jsonl].
- **Length half deferred.** The 16K→32K length prediction is not tested by the archive step [INFER].

## 2. Divergent (survived review)
- **(A) Prior causal evidence lowers the prior on C-0034.** Both reviews checked these numbers against the project log.
  - In the 12-02 json_kv part swap at 4.548 GiB, moving the knapsack's K bits into s0le (the project's J-search pick, an independent configuration) moved gold-span log-prob from −6.06 to −6.27 over 200 prompts [OBS:context/PROJECT_recent.md].
  - In the 12-01 swaps at 5.155 and 5.762 GiB, the K bits recovered 6–8 % of the gap [OBS:context/PROJECT_recent.md].
  - Review caveat: the −0.21 change has no equivalence bound, so "unchanged" is too strong. The 6–8 % figure concerns question classification (in-context learning), not retrieval [INFER].
- **(A) Coverage in the full archive, separately from the scored panel.** Measure the within-budget K-bit spread across the 10,520-configuration search archive. This shows whether the search space allows K variation at all, without assigning scores to untested configurations. Review fix: use a memory window of ≤ the budget (memory is a hard upper bound), not ±0.02 GiB [OBS:candidates/A.md] [OBS:process/directives.md].
- **(A) Report the weight background.** An earlier ledger note says a four-bit weight background once hid K-precision sensitivity, so each configuration's weight background should be reported [OBS:context/LEDGER.md].
- **(A) Length follow-up (former P3), conditional only.** Correlate each independent arm's 16K→32K recall change with its K bits. Review fixes:
  - C-0010's +4 → −32 recall change is a pick-minus-knapsack figure, not a within-configuration drop [OBS:RESEARCH.md].
  - It is unverified whether 32K outputs exist for the independent arms.
  - The "≤ 2 GPU-h" cost is unsupported [INFER].
- **(A) Within-configuration K dose-response (former P2), kept only as a diagnostic of local sensitivity.** Lower or raise K by one or two steps on s0le at both budgets and at 16K/32K, for about 6–10 L40S GPU-h [OBS:candidates/A.md]. It changes memory, so it cannot falsify the equal-memory claim. Both reviews flagged problems with its scale and its controls (see Dropped).
- **(B) Discordant-pair identification.** Count the pairs where the higher-K-precision configuration has lower weight precision. If there are none, recall cannot tell the two explanations apart [OBS:candidates/B.md] [INFER].
- **(B) Held-out-configuration comparison.** Fit one-predictor models (K bits only, weight bits only) and compare their mean absolute error in leave-one-configuration-out fits. For discordant pairs, also count the queries that each configuration alone answers correctly [OBS:candidates/B.md].
- **(B) Uncertainty.** Resampling queries measures prompt uncertainty only, conditional on the configurations. It cannot speak to new allocations, so configuration-omission sensitivity has to be reported as well [OBS:candidates/B.md].
- **(B) Memory confound.** If actual memory varies systematically with K bits, the equal-memory prediction stays unresolved [OBS:candidates/B.md].
- **(Reviews, applied to B) Requirements.**
  - The synthetic panel must be non-collinear: the two predictors cannot be affine transforms of each other, every training fold must have variation, and the planted predictor must beat its rival.
  - These must be frozen before any accuracy is read: the memory unit, minimum coverage, the handling of zero-variation folds, and the rule for "one configuration determines the conclusion" (the direction flips when that configuration is omitted).
  - State the expected chance of an unresolved result before running, given about 5–6 configurations [INFER].

## 3. Conflicts
| Conflict | A | B | Cheapest resolving action |
|---|---|---|---|
| Primary endpoint | Teacher-forced gold-span log-prob, with attention-W bits as a covariate | Exact-match retrieval accuracy, one predictor per model | Record both, with exact match as primary because it matches the ledger's "retrieval score". Report agreement between the two endpoints. Cost 0 GPU-h, part of the top experiment. |
| Inference unit | Item-clustered bootstrap | Configuration hold-out plus joint query-cluster resampling | Run the planted-panel power simulation on both. CPU minutes. |
| Readout scope | json_kv plus KILT RAG as secondary | json_kv only | Coverage audit of stored KILT outputs for the independent arms. 0 GPU-h. |
| Review preference | R1 prefers A for its coverage and prior evidence | R2 prefers B; it found A's decision rules fatal | No argument needed: the merged design adopts B's rules and A's audit. |

## 4. Dropped
- **A's rule "opposite signs of the W-adjusted log-prob slope means graveyard."** R2 judged it fatal. Conditioning on correlated weight bits can reverse a marginal slope, and log-prob can move while the answer stays correct, so this statistic is not the registered falsifier [INFER].
- **A's former P2 graveyard rule** ("a flat local dose-response kills C-0034"). R2 judged it fatal because a variable-memory, single-base intervention cannot retire an equal-memory predictive claim. Its controls are also invalid:
  - FP16 K cannot reproduce s0le, so it is not a known answer.
  - Requiring a large 2-bit drop assumes the effect under test.
  - The 2.8 log-prob scale comes from a *projection-weight* swap and does not calibrate a cache-bit step.

  The valid replacement control is a same-hardware replay of the original K setting. P2 survives only as an unranked parking-lot diagnostic.
- **A's 0.5-bit adequacy threshold.** It is arbitrary (R1). The merged design replaces it with the discordant-pair count plus a power simulation.
- No fabrication suspected; no graveyard duplicates. The needle/recall objectives in G-0004 and the head-granular K search were search objectives, and these are diagnostics.

## 5. Ranked shortlist
1. **Merged archive test** (B's identification and decision rules plus A's archive-coverage audit and weight-background reporting). 0 GPU-h. This is the only design whose outcome maps onto C-0034's registered falsifier at equal memory.
2. **Conditional 16K→32K length test** on the same configurations. Run it only if rank 1 finds discordant pairs and if 32K outputs exist; the cost is unknown until that availability check is done. It tests the second half of C-0034.
3. **s0le K dose-response with a replay control.** About 6–10 GPU-h. It measures local sensitivity only and has no decision power over C-0034.

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0034","status":"hypothesized","notes":"Iter 10 S1: prior part swaps (K bits moved json_kv gold-span log-prob -6.06 to -6.27 at 4.548 GiB; K recovered 6-8% of the classification gap at 5.155/5.762 GiB) lower the prior but cannot falsify the equal-memory claim. Next test is a 0 GPU-h archive analysis that first counts configuration pairs where key and weight precision rank in opposite orders."}
{"op":"add","id":"C-0035","kind":"question","title":"Do key and weight precision rankings disagree?","statement":"Among knapsack-independent intact configurations at 5.155 and 5.762 GiB on Qwen3-8B 16K, it is unknown whether any pairs exist where the higher-mean-key-bit configuration has lower mean weight bits, which is required for stored json_kv outputs to discriminate key precision from weight precision as retrieval predictors.","status":"open","evidence":[{"type":"log","ref":"context/PROJECT_recent.md"}],"parents":["C-0034"],"predictions":["The archive audit reports at least two discordant pairs per budget, at actual memory at or below the budget, with no systematic memory difference by key bits."],"falsified_by":"Zero discordant pairs at either budget, which makes C-0034's comparative prediction untestable on stored outputs.","source":"both"}
```

~~~prereg
# Preregistration — <E-id assigned by engine>: Key vs weight precision as retrieval predictors on archived independent configurations

**In plain words:** We test whether the memory-saving configurations that keep more bits in the attention-key cache also retrieve stored facts better, and whether key bits predict that better than weight bits do. We use only outputs that already exist, so the experiment costs no GPU time. If the two kinds of precision never rank the configurations differently, we will report that the question cannot be answered from the archive. If they do, the result supports or refutes the 16K half of C-0034.

- Type: discriminative (0 GPU-h archive analysis)
- Target claims: C-0034, C-0035
- Question: At equal memory, does mean key-cache bit-width predict json_kv exact-match accuracy better than mean weight bit-width across intact knapsack-independent configurations?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| H-K: key precision predicts retrieval (C-0034) | K-bit slope positive at both budgets (95% simultaneous CI > 0); K-only model has lower leave-one-config-out MAE than W-only at both budgets; discordant pairs favour higher-K config in unique-correct-query counts | W-only MAE lower, or slopes CI-overlapping 0 |
| H-W: weight precision is the stronger predictor | W-only MAE lower at both budgets; discordant pairs favour higher-W config | K-only MAE lower |
| H-flip: relation changes with budget (falsifier of C-0034) | Resolved opposite K-slope signs across budgets with ≥2 discordant pairs per budget | Same sign or unresolved |
| C-0035 identifiability | ≥2 discordant pairs per budget | 0–1 discordant pairs → outcome U (untestable) |

## Design
- Manipulated variable: none (observational). Predictors: mean K-cache bits per retained key element, and mean weight bits per parameter.
- Controlled/recorded variables: actual memory (must be ≤ budget, the hard upper bound), V bits, K group size, ThinK keep ratio, attention-W and MLP-W bits, weight background, prompt hashes, hardware, decoding settings, scoring rule.
- Eligibility frozen before reading outcomes: knapsack-independent provenance, deduplicated configs, aligned stored generations on common json_kv prompts. Knapsack excluded from every fit.
- Coverage audit (no outcomes read): for both the scored panel and the 10,520-config archive restricted to memory ≤ budget and ≥ budget − 0.02 GiB, report the K-bit spread, the W-bit spread, the number of distinct K values, and the discordant-pair count.
- Strongest simple baseline: the intercept-only model (configuration mean accuracy); both predictors must beat it to count.
- Model / data: Qwen3-8B, 16K, json_kv stored generations at 5.155 and 5.762 GiB; teacher-forced gold-span log-prob as secondary where stored logits exist.
- Seeds: no new generation. The analysis uses 3 bootstrap RNG seeds (0, 1, 2) for the query-cluster resampling, with 10,000 resamples each; conclusions must agree across the seeds.
- Known-answer tests:
  1. A synthetic non-collinear panel with the same configuration count, variation in every training fold, and recall planted linear in K bits. The K-only model must beat the W-only model in ≥ 95% of simulated draws and recover the planted slope within its CI. Then repeat with recall planted in W bits.
  2. Pairing any stored output with itself must give 0 uniquely correct queries in both directions.
  3. Re-reading stored s0le logits at 4.548 GiB must reproduce gold-span log-prob −6.10 (A100) or −6.06 (L40S) within 0.01.
  4. Power: report the simulated probability of outcome "unresolved" under the planted effect size, before reading real outcomes.

## Metrics
- Primary: json_kv exact-match accuracy (percentage points). The metrics are the K-bit slope per budget (pp per mean key bit), and the K-only minus W-only leave-one-config-out MAE (pp).
- Secondary:
  - gold-span log-prob slope, and how often exact match and log-prob agree;
  - discordant-pair unique-correct query counts;
  - configuration-omission sensitivity (the conclusion is "fragile" if omitting any single configuration flips the slope sign or the MAE ordering);
  - KILT RAG accuracy where stored outputs exist.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| U: <2 discordant pairs at either budget, memory confounded with K bits, or any known-answer test fails | Archive cannot discriminate | C-0035 answered negative; C-0034 stays hypothesized, missing contrast recorded | S1 (design a constructed contrast) |
| S: positive K slopes at both budgets and K-only MAE resolved lower at both, not fragile | 16K predictive association supported on this panel | C-0034 stays hypothesized (32K half untested); observation recorded | S8 then the conditional length test |
| W: W-only MAE resolved lower at both budgets | Evidence against C-0034's comparative prediction | Submit for audit; candidate for refutation in S8 | S8 |
| F: resolved opposite K-slope signs with ≥2 discordant pairs per budget | Meets C-0034's registered falsifier | Submit for audit; refuted in S8 if audit passes | S8 |
| I: anything else (CIs overlap, fragile) | Inconclusive | No change | S1 |

## Budget
- Max GPU-hours: 0 (CPU only on cpu-max10, as the 2026-12-02 PI directive requires)
- Max wall-clock: 6 h

## Pseudocode
```
cfgs = load_independent_archs(budgets=[5.155,5.762]); assert all(mem<=b)
cfgs = dedup(cfgs); check_alignment(prompt_hash, hw, decode, scorer) else outcome U
audit = coverage(cfgs) + coverage(archive_10520, mem in [b-0.02,b])
if discordant_pairs(cfgs, per_budget) < 2: return U
run_known_answer_tests(); assert pass else U
power = simulate_unresolved_prob(n_cfg)   # report before reading outcomes
acc = exact_match(stored_generations)       # outcomes read only here
for b in budgets:
    slope_K[b] = ols(acc ~ Kbits); mae_K[b], mae_W[b] = loco(acc~Kbits), loco(acc~Wbits)
CI = joint_query_cluster_bootstrap(seeds=[0,1,2], B=10000, simultaneous=True)
fragile = any(flip on omit_one_cfg)
apply decision table
```
~~~

~~~brief
**What changed.** Nothing has been measured yet. The test of the key-precision hypothesis is now sharper: before any outcome is read, we first ask whether the existing configurations can tell key precision apart from weight precision at all.
**Question.** Among the memory-matched configurations that did not come from the knapsack, do configurations with more bits in the attention-key cache retrieve stored facts better? Do key bits predict this better than weight bits?
**Result.** Both models proposed a free analysis on stored outputs, and the merged design is a single 0 GPU-hour experiment. It first counts pairs of configurations where key precision and weight precision rank them in opposite orders. With fewer than two such pairs per budget, the question cannot be answered from the archive. With enough pairs, it compares how well each kind of precision predicts json_kv exact-match accuracy on held-out configurations, at 5.155 and 5.762 GiB.
**Why we think so.** This is reasoning only. Earlier part swaps lower the prior: moving the key bits changed json_kv log-probability only from −6.06 to −6.27 (200 prompts, one budget), and the key bits recovered 6–8 % of a classification gap.
**What would prove it wrong.** Key-bit slopes with opposite signs at the two budgets, or weight bits predicting accuracy better at both budgets.
**Disagreements.** The two models disagreed on whether the main metric should be log-probability or exact match; exact match is primary and both are reported. The reviewers disagreed on which candidate was better; the merged design takes one candidate's decision rules and the other's coverage audit.
**Next.** Run the archive analysis (0 GPU-hours, a few CPU hours). Run the 16K→32K length check only if enough configuration pairs exist.
~~~

## Parking lot
- If K proves inert, the split of the json_kv effect between the score channel (query/key weights) and the value channel points to pricing attention weights. That belongs to another thread, not T06 [OBS:candidates/A.md].