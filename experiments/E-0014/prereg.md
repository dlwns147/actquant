# Preregistration — E-TBD: Exclusive-win decomposition by FP16 correctness (knapsack vs s0le)

**In plain words:** We take questions that the knapsack allocation and the fidelity-selected allocation `s0le` both answered under compression. On those questions, we ask whether the knapsack's extra correct answers are mostly cases where the uncompressed FP16 model was wrong (compression "correcting" the reference) or cases where FP16 was right and `s0le` broke it (preservation). If corrections dominate, any metric that measures closeness to FP16 can mislead the search. If preservation dominates, FP16-closeness points in the right direction. This uses only stored outputs, so it costs 0 GPU-hours.

- Type: discriminative (primary), diagnostic (secondary)
- Target claims: C-0041, C-0047, C-0048
- Depends on: none
- Question: At 5.155 and 5.762 GiB, is the knapsack's set of exclusive wins over `s0le` enriched for FP16 errors, in the same task family at both budgets?

## Machine-readable predictions
```predictions
- claim: C-0041
  metric: c41_n_families_fraction_count_contribution_lb_pos_both_budgets
  group: knapsack_minus_s0le
  direction: above
  threshold: 0.5
  why: "At least one eligible non-TREC-coarse family has simultaneous 95% lower bounds above zero for the FP16-wrong fraction difference, the FP16-wrong count difference and the FP16-wrong contribution difference at both 5.155 and 5.762 GiB; this is C-0041's full support rule."
- claim: C-0041
  metric: c41_n_families_not_fraction_excluded
  group: knapsack_minus_s0le
  direction: above
  threshold: 0.5
  why: "At least one eligible family has a fraction-difference simultaneous upper bound above zero at both budgets; a value of zero meets the registered falsifier."
- claim: C-0047
  metric: c46_n_families_pres_lb_pos_and_corr_ub_nonpos_both_budgets
  group: knapsack_minus_s0le
  direction: above
  threshold: 0.5
  why: "Preservation explains the advantage only if in one family at both budgets the FP16-correct contribution lower bound is above zero and the FP16-wrong contribution upper bound is at or below zero."
- claim: C-0048
  metric: c47_n_cells_resolved_outside_equivalence
  group: both_arms
  direction: below
  threshold: 0.5
  why: "Any arm-budget-bin cell whose correction-minus-spoil interval lies entirely outside plus or minus 5 pp refutes symmetric flipping."
- claim: C-0048
  metric: c47_all_cells_within_equivalence
  group: both_arms
  direction: above
  threshold: 0.5
  why: "Symmetric flipping is supported only if every eligible cell's interval lies within plus or minus 5 pp (indicator 1/0)."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted if true | Predicted if false |
|---|---|---|
| C-0041 (compression corrects FP16 errors) | In one eligible non-TREC-coarse family, at both target budgets, the knapsack has a positive FP16-wrong fraction difference, count difference and contribution difference relative to `s0le` (all simultaneous lower bounds above 0) | Each eligible family has a fraction upper bound at or below 0 at one or more target budgets |
| C-0047 (preservation explains the advantage) | Same family, both budgets: the FP16-correct contribution has a lower bound above 0 and the FP16-wrong contribution has an upper bound at or below 0 | Each eligible family has an FP16-correct contribution upper bound at or below 0 at one or more budgets |
| Alternative from candidate A: comparable correction rates among exclusive wins | The fraction difference is near 0 while the count difference can be positive. No equivalence tolerance is registered, so it is reported descriptively, not tested. | — |
| C-0048 (symmetric near-tie flipping; candidate B) | Correction minus spoil is within ±5 pp in every eligible margin cell | Some cell lies entirely outside ±5 pp |

Neither C-0047 nor C-0048 implies a sign for the exclusive-win fraction difference. Preservation and symmetry condition on different item sets from that difference, so none of the primary contrasts is used to discriminate them from C-0041 beyond the rules stated here.

## Design
- **Arms.** FP16, knapsack and `s0le` on the historical Qwen3-8B 16K panel (HELMET-200 and LongBench-16K, A100 archive).
- **Budgets.** The target budgets are 5.155 and 5.762 GiB. 4.548 and 5.357 GiB are descriptive only.
- **Frozen before any win is examined:**
  - run manifests and official scorers;
  - family membership and original task weights;
  - the eligible-family list;
  - the margin bins;
  - the bound procedure;
  - the commit hash of the analysis script.
- **Family membership.** Families come from the benchmark's own grouping. HELMET-200 has recall (json_kv), RAG/KILT, re-rank (msmarco) and ICL without TREC coarse. LongBench-16K uses its manifest categories. TREC coarse is descriptive only.
- **Eligibility.** A family is eligible if, at *both* target budgets, it contains at least one binary-scored task with aligned triples (same prompt, reference answer, decoding settings and hardware for all three arms).
- **Graded tasks.** Graded tasks are reported by FP16 zero, partial and full credit and excluded from the confirmatory contrasts.
- **Missing cells.** A cell missing an arm is excluded on its own; complete cells stay analyzable. Missing comparable logits disable only the secondary (C-0048) analysis for that cell.
- **Strongest simple baseline.** The official paired knapsack-minus-`s0le` score on the same rows.
- **Seeds.** These are archived single runs. Run and seed counts come from the manifests and are reported. Intervals describe item uncertainty conditional on the archived runs.
- **Known-answer tests:**
  1. A's four-item fixture, through the real join and scorer. Expected fractions are 2/2 and 0/1; contributions are +50, −25 and +25 pp; swapping the arm names reverses every sign.
  2. On real data, correction plus preservation contributions equal the official paired difference exactly, per task and budget.
  3. TREC coarse aggregates recomputed from stored outputs equal the archive's stored aggregates exactly.
  4. If two FP16 passes exist, they have zero disagreements under deterministic decoding; any disagreement is reported.
  5. Two-label synthetic margin fixture. 10,000 items with FP16 margins drawn from N(0, 2) nats, and symmetric Gaussian noise (σ = 0.5 nats) added to both label scores, must give correction minus spoil within ±2 pp in every bin. Adding +0.5 nats to the gold score must give correction above spoil in the lowest bin. The fixture uses two labels because the maximum over several incorrect labels would make symmetry inexact.

## Metrics
**Primary (binary-scored tasks).** For each task, arm and budget:
- **Exclusive-win counts.** E_K and E_S are the numbers of exclusive wins for the knapsack and `s0le`. W_K and W_S are how many of those FP16 got wrong.
- **FP16-wrong fraction.** f = W/E. It is undefined when E = 0.
- **Correction contribution.** 100·(W_K − W_S)/N, in pp of the whole task.
- **Preservation contribution.** 100·((E_K−W_K) − (E_S−W_S))/N, in pp.
- **Family fraction difference.** The original-weight average of per-task (f_K − f_S), renormalized over the tasks where both fractions are defined in the full data. That defined-task set is frozen at that point.
- **Undefined tasks in bootstrap replicates.** If any task in the frozen defined set has an undefined fraction in a replicate, that replicate's family fraction difference is treated as unbounded in both directions. Bounds therefore widen conservatively, and the share of such replicates is reported.
- **Empty defined set.** If the defined set is empty, the family's fraction contrast is unresolved.
- **Family count difference.** The unweighted sum of (W_K − W_S).
- **Family contribution differences.** Original-weight averages of the per-task contributions.

**Secondary (classification tasks with stored full-label scores).**
- **Full-label score.** s(y) is the summed token log-probability of the complete terminated label string y. It is taken at the same decision prefix and label map.
- **FP16 margin.** m = s_FP16(gold) − max over y≠gold of s_FP16(y). This is positive on FP16-correct items and negative on FP16-wrong items.
- **Matching rule.** An item enters the analysis only if FP16's full-label argmax equals FP16's officially scored answer. Mismatches are counted and reported.
- **Bins.** |m| ∈ [0,0.5), [0.5,1), [1,2), [2,∞) nats.
- **Rates.** In each bin, the correction rate is the share of FP16-wrong items the arm answers correctly, and the spoil rate is the share of FP16-correct items the arm answers wrong. A cell is eligible if it has at least 20 items in each FP16 stratum.
- **Equivalence tolerance.** ±5 pp. It was chosen a priori, without an empirical basis.
- **Also reported:** each win's route (label-score reversal vs. parsing or formatting) and the generated token IDs for every discordant item.

**Intervals.**
- **Bootstrap.** 10,000 replicates resampling unique query clusters (the E-0001 deduplication) jointly across arms, tasks that share queries, and budgets.
- **Primary bounds.** Simultaneous 95% two-sided percentile bounds, Bonferroni-corrected over (number of eligible families) × 2 target budgets × 4 contrasts (fraction, count, correction contribution, preservation contribution).
- **Secondary bounds.** Simultaneous 90% bounds, Bonferroni-corrected over arms × budgets × eligible bins.

## Decision rule (outcome → next action)
For C-0041, call a family *fraction-excluded* if its fraction-difference upper bound is at or below 0 at one or both target budgets. The rows below are mutually exclusive. A supporting family has positive lower bounds at both budgets, so it cannot be fraction-excluded. The prediction-failed row requires a non-excluded family, which the refutation row rules out.

| Outcome | Interpretation | Claim status change (only after audit) | Next stage |
|---|---|---|---|
| Some eligible family has lower bounds above 0 for fraction, count and correction contribution at both target budgets | Allocation-specific correction exists beyond TREC coarse | C-0041 → supported | S2/S3. Raise priority of C-0042 (ranking configurations by the stability of their own answers under shuffles, with no FP16 reference) |
| Every eligible family is fraction-excluded, and eligible families include at least one HELMET-200 non-TREC family and one LongBench-16K family | The registered falsifier is met | C-0041 → refuted. The TREC coarse gain stays a single-task question for T01 (constant class-preference offset) and T02 (improved within-pair question ordering) | S8 |
| No family supports, at least one family is not fraction-excluded, and every family has an upper bound at or below 0 for count or correction contribution at one or more budgets | The joint prediction failed without meeting the registered falsifier | C-0041 stays hypothesized; record this as an observation | S1, re-examine the falsifier |
| Anything else: intervals span 0, coverage is short, or results are positive at one budget and unresolved at the other | Unresolved | C-0041 stays hypothesized. Any family–budget cell with all three lower bounds above 0 is recorded as an observation naming its budget | S1, with the missing comparison named (for example a targeted A100 FP16 replay for the unresolved budget) |
| C-0047's rule is met in some family | Preservation explains the advantage there | C-0047 → supported | S2; links to C-0039 (error projected onto answer-discriminating directions) |
| C-0047's falsifier is met | — | C-0047 → refuted | — |
| C-0048: every eligible cell is within ±5 pp / some cell lies entirely outside ±5 pp / anything else | Symmetric flipping / asymmetric flipping / unresolved | supported / refuted / hypothesized. This has no effect on C-0041. | — |

## Budget
- Max GPU-hours: 0. This is a CPU job via `sbatch -p cpu-max10 -q nogpu`. If the inventory shows FP16 outputs are missing, the replay becomes a separate experiment (rough guess 4–8 A100 GPU-hours) to be priced after the inventory.
- Max wall-clock: 24 h.

## Pseudocode
```
manifest = freeze(runs, scorers, families, weights, bins, bound_proc, script_hash)
assert fixture_4item() == expected and swap_reverses_signs()
assert synthetic_margin_fixture_ok()
inv = inventory(manifest)            # task x budget x arm alignment; emitted first
for cell in inv.complete_cells:
    rows = join(FP16, K, S, cell)
    assert corr_contrib + pres_contrib == official_diff(rows)
    record E, W, f, contributions, routes, tokens
    if full_label_scores(cell): margin_analysis(cell)
bootstrap(clusters, 10000, joint over arms/tasks/budgets)
bounds = bonferroni_percentile(alpha=0.05 primary, 0.10 secondary)
emit metrics.json incl. indicator metrics above; descriptive rows for 4.548, 5.357 GiB and TREC coarse
```
