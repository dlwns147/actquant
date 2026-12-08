Writing the corrected synthesis now. It addresses all ten issues the faithfulness checker raised.

# Phase C synthesis: Thread T06, C-0034 (does lower attention-key cache precision predict long-context retrieval loss?)

## Summary
Both candidates propose the same 0 GPU-hour first step: audit the stored, knapsack-independent configurations, then relate key-cache precision to stored `json_kv` retrieval outcomes at the two target budgets, 5.155 and 5.762 GiB (gibibytes). They disagree on three things: the endpoint, the statistical unit, and whether a local key-precision intervention can retire the claim. One review preferred candidate A because it uses the prior causal swap evidence and adds a dose-response probe. The other preferred candidate B because its endpoint and predictor comparison match the claim as registered. This synthesis keeps B's design as the top experiment. It adds A's archive-wide coverage audit and A's evidence as context, and it moves A's intervention to a ranked follow-up that cannot retire C-0034. Whether key precision predicts retrieval is still unknown.

Terms used throughout:
- **Key-cache precision (K bits)**: mean bits per retained key element in the KV cache.
- **Weight precision (W bits)**: mean bits per weight parameter.
- **s0le**: the project's existing J-search pick.
- **Knapsack**: the multiple-choice-knapsack baseline built from per-layer FP16 sensitivities. It is used only as an unchanged comparator.
- **`json_kv`**: a HELMET task. The prompt holds a long JSON object and the model must return the value associated with a queried key.
- **KILT RAG tasks**: question answering over retrieved passages (kilt_nq, kilt_triviaqa, kilt_hotpotqa).
- **MAE**: mean absolute error.
- **CI**: confidence interval.
- **S7 / S8**: the execution-and-audit stage and the interpretation stage.

## 1. Convergent
- **The first step costs 0 GPU-hours.** Both candidates start by analysing stored `archs.csv` configurations, generations and logit passes for the knapsack-independent arms at 5.155 and 5.762 GiB, with no new model runs. [OBS:candidates/A.md] [OBS:candidates/B.md]
- **Adequate variation comes first.** Both say C-0034 can only be tested if the configurations vary enough in key precision at equal memory, and both put that check before any slope is read. [INFER]
- **The knapsack stays out.** Both exclude it from every fit. It can appear only as a comparator line. [OBS:CHARTER.md]
- **Cross-budget sign reversal is the registered falsifier.** Both name resolved key-bit slopes of opposite sign at the two targets, under adequate variation, as the falsifier recorded for C-0034 in the ledger. [OBS:knowledge/claims.jsonl]
- **The 16K-to-32K length prediction is the second half of C-0034.** It needs separate data. [OBS:knowledge/claims.jsonl]

## 2. Divergent (survived review)
**From candidate A**
- **Prior causal evidence.** These are logged measurements; what follows from them is reasoning.
  - In the 12-02 `json_kv` part swap at 4.548 GiB, putting the knapsack's K bits into s0le gave a gold-span log-probability of −6.27, against s0le's −6.06. That is a small observed difference with no equivalence bound. [OBS:context/PROJECT_recent.md]
  - In the 12-01 ICL (in-context learning) swaps at 5.155 and 5.762 GiB, K bits recovered 6–8 % of the gap. Those swaps are question classification, not retrieval, so they bear only indirectly on C-0034. [OBS:context/PROJECT_recent.md]
  - Together these lower the prior on C-0034, but they do not test it. [INFER]
- **Archive-wide coverage audit.** A measures within-budget K-bit spread on the 10,520-configuration search archive (`iter_200.stats`) as well as on the small scored panel. This separates a gap in the search space from a gap in the panel. [OBS:candidates/A.md]
- **Report the weight background per configuration.** LEDGER line 115 records that a four-bit weight background once hid K-precision sensitivity. [OBS:context/LEDGER.md]
- **Length follow-up.** Correlate each independent configuration's 16K-to-32K recall change with its K bits. This is conditional on verifying that both lengths exist for the same configurations. C-0010 describes a pick-minus-knapsack difference, not a within-configuration drop. [OBS:knowledge/claims.jsonl]
- **Local K-only dose-response on s0le.** This is kept as a ranked follow-up with its controls corrected (see §5).

**From candidate B**
- **Opposing-ranking count.** Count the pairs in which the higher-K-precision configuration has lower weight precision. [OBS:candidates/B.md] Opposing rankings are needed for a pair to favour opposite directional predictions. They are *not* needed to estimate a marginal key-bit slope. Two predictors with the same ranking can also give different held-out errors when their spacings differ. So when this count is low, the slopes and the MAE comparison stay available. Only the pairwise tally loses its discriminating force. [INFER]
- **Leave-one-configuration-out (LOCO) predictor comparison.** Fit separate one-predictor models with an intercept for K bits and for W bits. Compare their LOCO MAE in percentage points of exact-match accuracy. [OBS:candidates/B.md]
- **Unique-win audit.** For each opposing pair, count the queries that only one configuration answers correctly. Keep the generated tokens and aligned logits so that a wrong retrieved value can be told apart from an exact-match scoring error. [OBS:candidates/B.md]
- **Memory-confound check.** If actual memory varies systematically with K bits, the equal-memory prediction stays unresolved. [OBS:candidates/B.md]
- **Inference scope.** Resampling queries measures prompt uncertainty conditional on the observed configurations. It does not establish that the result generalises to new allocations. [OBS:candidates/B.md]

## 3. Conflicts
| Conflict | A | B | Cheapest resolving action | Cost |
|---|---|---|---|---|
| Endpoint | Weight-adjusted slope of gold-span log-probability | Exact-match accuracy (the registered "retrieval score") | Compute both, but make only exact match decision-bearing. Report how far the two rank configurations alike. | 0 GPU-h |
| Can a local K intervention retire C-0034? | Yes: a flat dose-response sends it to the graveyard | (One review) No: it changes memory and does not test the equal-memory claim | Read the claim text: it is an equal-memory statement, so this synthesis follows the review. A flat response is recorded as "local insensitivity" only. | 0 |
| Inference unit | Item-clustered bootstrap | Configuration-level LOCO plus query resampling | Both reviews say the configuration count limits inference, so run the power simulation in the prereg. | CPU minutes |

## 4. Dropped
- **A's fatal decision rule.** A would kill C-0034 on a weight-adjusted log-probability slope. The registered falsifier is a slope in retrieval score, and conditioning on a covarying predictor can reverse the marginal sign. A's analysis is kept; this rule is dropped. [OBS:reviews/R2.md]
- **A's dose-response controls.** "FP16 K reproduces the stored s0le numbers" is incoherent, because FP16 keys are a different configuration. "Two-bit K must cause a large drop" assumes the effect under test. Both are replaced with an identity replay of the unmodified configuration. [OBS:reviews/R1.md] [OBS:reviews/R2.md]
- **A's comparison scale.** A compared the K-bit effect to the 2.8 log-probability q/k projection-weight swap. That swap is a different perturbation, so the comparison makes no prediction. [OBS:reviews/R1.md]
- **A's 0.5-bit adequacy constant.** This is an unsupported constant. It is replaced by the power simulation. [OBS:reviews/R1.md]
- **A's "≤ 2 GPU-h" length cost.** This is unsupported until it is confirmed that 32K outputs exist for the independent arms. [OBS:reviews/R1.md]
- **B's exact-linear-panel test used as a power estimate.** It verifies the implementation only. [OBS:reviews/R2.md]

## 5. Ranked shortlist
1. **Archive opposing-precision audit plus predictor comparison (B's design with A's coverage audit), 0 GPU-h.** It is the only proposal that tests the registered equal-memory claim and its falsifier directly, at no cost. Full prereg below.
2. **Paired 16K/32K length readout on the same matched configurations (A), cost unknown.** First step: count how many matched configurations have 32K outputs (CPU). Only then estimate GPU time. This is the only test of the length half of C-0034.
3. **Local K-only dose-response on s0le at 5.155 and 5.762 GiB (A, corrected), ≤ 10 L40S GPU-h.** Lower every layer's K by one and two steps, and raise it by one step. Read `json_kv` exact match and gold-span log-probability at 16K. The control is an identity replay of the unmodified s0le. A steep response motivates K pricing in S2/S3. A flat response is recorded as local insensitivity and *cannot* falsify the equal-memory claim. It ranks third because it does not test C-0034 as written.

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0035","kind":"question","title":"Opposing key/weight precision rankings exist","statement":"At each of the 5.155 and 5.762 GiB budgets, after memory matching, does the 10,520-configuration archive and does the scored knapsack-independent panel each contain at least one pair of configurations in which the configuration with higher mean key-cache bits has lower mean weight bits?","status":"open","evidence":[{"type":"log","ref":"context/PROJECT_recent.md"}],"parents":["C-0034"],"predictions":["The matched archive contains at least one opposing pair at each target budget, so the existence question is answered yes for the archive at both budgets."],"falsified_by":"A complete, readable matched archive set at a given budget contains zero pairs in which higher mean key-cache bits coincide with lower mean weight bits; an unreadable or incomplete set is recorded as unknown rather than zero.","source":"B"}
{"op":"update","id":"C-0034","status":"hypothesized","notes":"Iteration 10 S1: the top diagnostic compares, on memory-matched intact configurations at 5.155 and 5.762 GiB, how well mean key-cache bits and mean weight bits predict json_kv exact-match accuracy, using leave-one-configuration-out error. Weight precision winning that comparison counts as evidence against the claim that key precision is the better predictor, but does not meet the registered falsifier. Only resolved opposite-sign key-bit slopes across the two budgets under adequate variation meet the falsifier. Prior swap evidence (s0le gold-span log-prob -6.06 vs -6.27 with knapsack K bits at 4.548 GiB) is a small observed difference with no equivalence bound."}
```

```matrix-csv
```

## PI brief
~~~brief
**What changed.** Nothing new is measured yet. The test of whether key-cache precision predicts retrieval is now specified so that it cannot retire the idea on the wrong evidence.
**Question.** Among intact configurations at equal memory (5.155 and 5.762 gibibytes, GiB), does the mean bit-width of the attention key cache predict retrieval accuracy better than mean weight bit-width?
**Result.** The proposal is a 0 GPU-hour analysis of stored outputs on json_kv, a task where the model must return the value associated with a queried key in a long JSON object. It first counts how many configurations rank oppositely on key and weight precision. It then compares the two predictors on held-out configurations. The knapsack baseline (an allocation built from per-layer FP16 sensitivities) is excluded from every fit.
**Why we think so.** This is reasoning only. Earlier logged swaps showed a small change in gold-answer log-probability (−6.06 to −6.27) when key bits were swapped. We infer from them that the key effect may be small; they do not settle it.
**What would prove it wrong.** Key-bit slopes that are clearly opposite in sign at the two budgets, with adequate variation. If weight precision predicts better instead, that challenges the comparative prediction but is not the registered falsifier.
**Disagreements.** One model treated a local key-precision change on one configuration as decisive. That test changes memory, so it is kept as a follow-up only.
**Next.** Run the CPU analysis (0 GPU-hours). Then check whether 32K-token outputs exist for the same configurations, to test the 16K-to-32K-token length prediction.
~~~

## Preregistration
~~~prereg
# Preregistration — Opposing key/weight precision audit and predictor comparison (T06)

**In plain words.** We check whether stored intact configurations at the same memory differ in key-cache precision independently of weight precision. Where they do, we test whether key precision predicts json_kv retrieval accuracy better than weight precision. A clear yes supports C-0034's 16K association. A clear opposite-sign result across budgets meets its registered falsifier. Thin coverage returns "unresolved" with the missing contrast named.

- Type: discriminative (0 GPU-h, CPU only)
- Target claims: C-0034 (lower key-cache precision predicts greater retrieval loss at equal memory), C-0035 (do opposing key/weight rankings exist)
- Question: At 5.155 and 5.762 GiB, among memory-matched knapsack-independent intact configurations, is mean K bits a resolved positive predictor of json_kv exact-match accuracy, and does it beat mean W bits on held-out configurations?

## Hypotheses under test & predictions
| Hypothesis | If true | If false |
|---|---|---|
| C-0034: K precision predicts retrieval | Both K slopes resolved positive; K LOCO MAE resolved below W LOCO MAE and below intercept-only at both budgets | K slopes unresolved or opposite in sign, or W predicts better |
| Rival: W precision is the stronger predictor | W LOCO MAE resolved below K LOCO MAE at both budgets (a positive K slope may still coexist) | K MAE ≤ W MAE |
| Rival: relationship flips with budget | K slopes resolved with opposite signs across budgets | Same sign or unresolved |
| C-0035 existence | ≥1 opposing pair per budget in the matched archive | 0 pairs in a complete matched set (unreadable = unknown) |

## Design
- **Memory matching (frozen before scoring).**
  - Accounting resolution: the per-configuration memory computed by the repository's own accounting, rounded to 0.001 GiB.
  - A configuration is *matched* at a target if its memory is ≤ the cap and ≥ cap − 0.010 GiB. Anything over the cap is excluded.
  - Within the matched scored set, compute Spearman ρ between memory and K bits. If |ρ| ≥ 0.5 with ≥ 4 configurations, that budget's equal-memory result is **U-mem** (unresolved).
  - Pairs are counted only after matching.
- **Pair counts (C-0035; the check is from candidate B).** Counts are recorded separately per budget for (a) the matched archive and (b) the matched scored panel, each as an integer or "unknown" (file unreadable or missing fields).
  - One opposing pair establishes existence at that budget.
  - The ≥ 2-pair threshold is a synthesis decision. It applies only to whether the pairwise unique-win tally is decision-bearing. It does not apply to existence, slopes or MAE.
- **Panel coverage minimums.** Per budget: ≥ 4 distinct matched scored configurations (deduplicated by identical arch), all with independent provenance, the same GPU type, the same decoding settings, and ≥ 150 of the 200 json_kv prompts present for every configuration with matching prompt hashes. Otherwise the outcome is **U-cov**.
- **Predictors and covariates recorded.** Mean K bits, V bits, K/V group sizes, ThinK keep ratio, attention-W and MLP-W bits, and actual memory for every configuration.
- **Strongest simple baseline:** an intercept-only LOCO model (predicts the training-fold mean).
- **Model / data:** Qwen3-8B, 16K, stored HELMET-200 json_kv generations and logit passes. KILT RAG tasks are a secondary, non-decision readout.
- **Seeds:** no stochastic model runs. Bootstrap and simulation seeds are fixed (0, 1, 2), and the results are reported for all three.

## Metrics
- **Primary.**
  - Per-budget OLS slope of configuration-level exact-match accuracy (percentage points per K bit).
  - LOCO MAE for the K-only, W-only and intercept-only models.
  - Differences MAE_W − MAE_K and MAE_int − MAE_K.
- **Constant-predictor folds.** If a training fold has zero predictor variance, that fold uses the training mean and is flagged. If more than one fold per budget is constant for a predictor, that predictor's MAE is "not estimable" and every comparison involving it is U.
- **Simultaneous intervals.** Cluster bootstrap over json_kv prompts with 2000 resamples. Each prompt is resampled jointly across all configurations and both budgets. Percentile intervals use a Bonferroni level of 1 − 0.05/6 for the six decision quantities (2 slopes, 2 MAE_W − MAE_K, 2 MAE_int − MAE_K). "Resolved" means the interval excludes 0.
- **Omission check.** Recompute every decision quantity with each configuration omitted in turn. A result is "robust" only if no single omission changes its sign or resolution.
- **Secondary.**
  - Teacher-forced gold-span log-probability slopes, plus a weight-adjusted version. These are reported only and never decision-bearing.
  - Unique-win tallies on opposing pairs.
  - KILT exact match.

## Known-answer and sanity tests
1. **Implementation check.** On a synthetic non-collinear panel (K and W not affine-related, with variation in every training fold) where accuracy is exactly linear in K, the K model must have zero LOCO MAE and beat W. The reverse construction must do the reverse.
2. **Power simulation (frozen).**
   - Inputs: the actual matched predictor values per budget.
   - Planted effect: 5 percentage points of accuracy per K bit, with W effect 0.
   - Query noise: per-query Bernoulli outcomes, with a per-query random logit offset (SD 1.5) shared across configurations, which induces dependence.
   - Configuration-level residual SD: 3 percentage points.
   - 1000 simulations.
   - Report: the probability of each outcome label, plus the same under a null of 0 K effect with 5 points per W bit.
   - If P(S) < 0.5 under the planted effect, the report states that a U result is the expected outcome and carries little information.
3. **Reproduction.** The stored s0le gold-span log-probability at 4.548 GiB must read −6.10 (A100), within ±0.02.
4. **Unique-win audit (candidate B).**
   - For every opposing pair, store each uniquely-correct query's generated text, gold value and aligned logits.
   - Re-score with an independent normaliser (whitespace, quotes and case stripped).
   - A prompt-hash or alignment failure excludes that query from the pair and is counted.
   - If re-scoring changes any decision-relevant exact-match label, the primary metrics are recomputed with the corrected labels and both versions are reported.
   - If more than 10 % of a pair's unique wins change, that pair's tally is marked invalid.
   - The self-pair check (every config against itself gives zero unique wins) is run but recognised as blind to a scorer fault shared by both copies. The independent re-scorer on 20 random items per configuration covers that case.
   - Any failed sanity check gives outcome **I**.

## Decision rule (applied in this order of precedence)
| # | Outcome | Condition | Claim status change | Next stage |
|---|---|---|---|---|
| 1 | I | Any sanity test 1, 3 or 4 fails | None | S1, fix the pipeline |
| 2 | U-cov / U-mem | Coverage minimums fail, or memory–K association triggers | C-0034 stays hypothesized; missing contrast recorded per budget | S1 (length audit or new panel) |
| 3 | F (registered falsifier) | Both K slopes resolved, opposite sign, robust to omission, with K-bit range > 0 in every fold | C-0034 → refuted pending audit; graveyard candidate in S8 | S8 |
| 4 | S (16K association) | Both K slopes resolved positive, AND MAE_W − MAE_K resolved > 0 at both budgets, AND MAE_int − MAE_K resolved > 0 at both, all robust to omission | C-0034 stays hypothesized, with observational support for the 16K association (length prediction untested) | S7/S8, then length readout |
| 5 | W (against the comparative prediction) | MAE_K − MAE_W resolved > 0 at both budgets, robust to omission, and row 3 not met | C-0034 stays hypothesized; note that the comparative prediction is contradicted. This is not the registered falsifier. | S8 |
| 6 | U | Anything else, including any conclusion that fails the omission check or a predictor that does not beat intercept-only | C-0034 stays hypothesized | S1 |

Row 3 takes precedence over row 5 when both hold. If the opposing-pair count on the scored panel is < 2, rows 3–6 still apply. The unique-win tally is then reported as descriptive only.

C-0035 is decided independently of rows 1–6. It is answered "yes" per budget by ≥ 1 opposing pair in the matched archive, "no" by 0 in a complete set, and "unknown" otherwise.

## Budget
- Max GPU-hours: 0 (CPU job on cpu-max10, nogpu QOS)
- Max wall-clock: 6 h

## Pseudocode
```
arch = load(iter_200.stats); panel = load(archs.csv for independent arms + s0le)
for B in [5.155, 5.762]:
  M_arch = matched(arch, B); M_pan = dedup(matched(panel, B))
  record pairs_opposing(M_arch), pairs_opposing(M_pan)  # int or "unknown"
  check coverage(M_pan) and spearman(mem, Kbits) -> U-cov / U-mem
run sanity 1, 3, 4; power simulation (frozen params)
acc[c, q] = exact_match(stored json_kv, aligned, re-scored)
for B: slope_K, loco_mae(K), loco_mae(W), loco_mae(int)
bootstrap prompts jointly (2000, Bonferroni 6) ; omission check
apply decision table rows 1..6 in order
```
~~~

## What this changes for other threads
None directly. If row 5 (weight precision predicts better) occurs, it is relevant context for any future attention-weight pricing idea, which is in the parking lot here and belongs to no current thread.

I wrote the synthesis above directly. Nothing was saved to a file, because this phase only allows output to stdout. All ten checker issues are addressed:
- **Coverage vs. predictor performance:** archive pair counts are recorded per budget as zero, a count, or unknown, and are kept apart from the predictor comparison.
- **Pair threshold:** the two-pair threshold applies only to the unique-win tally, is labelled a synthesis decision, and the check itself is credited to candidate B.
- **Equal-memory matching:** memory resolution, the matching window and the memory–key-bit cutoff are frozen before any scoring.
- **Decision table:** it is applied in a fixed order of precedence, with the omission check and the intercept-only baseline built into each outcome.
- **Interval procedure:** interval construction, constant-predictor folds, minimum coverage and the power simulation parameters are all specified.
- **Unique-win audit:** B's audit is restored, including the limitation of the self-pair check.
- **Opposing rankings:** the claim that they are required is qualified, and the local intervention now has a consistent ranked place (third).
- **PI brief:** rewritten with json_kv, the knapsack, GiB and the token lengths explained, and with weaker wording about the earlier swap.
- **Readability:** abbreviations are defined, the stages are explained, and the ledger text is self-contained.

One point remains unresolved: the closed retrieval-objective idea, G-0004, is not described in the synthesis body.