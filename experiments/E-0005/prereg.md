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
