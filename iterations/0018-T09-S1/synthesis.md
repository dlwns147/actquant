# Synthesis — Thread T09, Stage S1 (diagnose): does compression correct FP16 reference errors? (C-0041)

## Summary
Both candidates propose the same core diagnostic. It is a CPU-only analysis of archived outputs that splits each compressed allocation's *exclusive wins* by whether the 16-bit floating-point reference model (FP16) answered that item correctly. An exclusive win is an item that only one of the two compressed arms answers correctly. The two arms are the knapsack comparator and `s0le`, the allocation picked by the prose-fidelity score J. [INFER] Candidate A specifies that decomposition rigorously: frozen manifests, a known-answer fixture, contributions that must add back up, and no binarization of graded scores. Candidate B adds a secondary margin-conditioned reading and an archive-availability check. Its random-compression proposal is dropped for charter violations. [OBS:reviews/R1.md] [OBS:reviews/R2.md] This revision fixes every issue the faithfulness checker raised:
- mutually exclusive decision rows;
- a full machine-readable support rule;
- defined handling of undefined fractions;
- a repaired margin definition with an equivalence tolerance and the synthetic symmetry fixture;
- separate alternatives from the two candidates;
- a corrected evidence record;
- a self-contained brief.

Confidence that the design is sound is moderate to high. Confidence that it will *resolve* C-0041 is low, because the archived panels have about 200 items per task (R1's power concern). [INFER]

---

## 1. Convergent (both candidates)

- **Core measurement.** Use stored outputs with no new verdict items. On each item, cross-classify correctness for the knapsack, `s0le` and FP16. For each arm, report the number of exclusive wins and how many of them FP16 got wrong. Also report the FP16-wrong fraction and the FP16-wrong score contribution. These are exactly the quantities in C-0041's registered prediction. [INFER]
- **Competing explanation: preservation.** The knapsack may win mainly by keeping FP16-correct answers that `s0le` loses. Both candidates name this alternative. [INFER]
- **Resampling.** Paired uncertainty comes from a query-cluster bootstrap. The cluster definition is the query-cluster deduplication used in E-0001, the earlier verdict-coverage audit. [INFER]
- **Scope of TREC coarse.** TREC coarse motivated the hypothesis, so it is not part of the confirmatory test. T01 and T02 own its mechanism. [OBS:knowledge/claims.jsonl]
- **Cost.** 0 GPU-hours if the archive holds aligned FP16 outputs. [INFER]
- **Motivating observation.** C-0008 (identity-label TREC coarse comparison on L40S) found FP16 at 0.680 accuracy, `s0le` at 0.680 at 5.762 GiB, and the knapsack at 0.789 at both 5.155 and 5.762 GiB. On TREC fine and Banking77, the knapsack only matched FP16. [OBS:knowledge/claims.jsonl]

## 2. Divergent (one candidate only; survived review)

**From A**
- **Known-answer fixture.** A four-item binary fixture is run through the real join and scorer:
  - The knapsack has two exclusive wins, both on FP16 errors.
  - `s0le` has one exclusive win, on an FP16-correct item.
  - Both arms share one correct answer.
  - Expected FP16-wrong fractions are 2/2 and 0/1. The correction contribution is +50 percentage points (pp), the preservation contribution is −25 pp, and the total is +25 pp.
  - Swapping the arm names must reverse every sign. On real data, the stratum contributions must add back up to the official paired difference. [INFER]
- **No binarization of graded scores.** Graded tasks keep official per-item scores and are reported by FP16 zero, partial and full credit. [INFER]
- **Undefined fractions.** An arm with zero exclusive wins has an undefined fraction. [INFER]
- **Not independent evidence.** The count and contribution contrasts are algebraically linked, so they are not independent confirmations. [INFER]
- **Route recording.** For each win, record whether it came from a label-score reversal at the decision prefix or from parsing or formatting. [INFER]
- **Limits of the diagnostic.** A verified reversal does not show how much J, evaluated on separate prose prompts, penalized that item. [INFER]
- **A's third alternative, "comparable correction rates".** Both arms correct FP16 errors at similar rates *among their exclusive wins*. The knapsack's larger correction count would then come only from having more exclusive wins. This conditions on each arm's exclusive-win set. [INFER]

**From B**
- **Margin-conditioned reading (secondary analysis).** This compares correction rates and spoil rates at matched FP16 margin. It asks whether changes concentrate on close FP16 decisions and are symmetric. This alternative is *distinct* from A's: it conditions on FP16 correctness and margin, not on exclusive-win sets. It becomes C-0048 below. [INFER]
- **Synthetic symmetric-perturbation check.** Under symmetric perturbation, correction rate equals spoil rate at matched margin. This is restored below as a two-label synthetic fixture. [INFER]
- **FP16 determinism check.** Two stored FP16 passes on the same items should disagree nowhere if decoding is deterministic. [INFER]
- **Explicit availability check.** First confirm whether FP16 verdict outputs exist for HELMET-200 and LongBench-16K. If they do not, one FP16 A100 pass is needed. Its cost is B's unmeasured guess of 4–8 GPU-hours. [INFER]

**From the reviews (adopted as fixes)**
- **Inventory first.** The first deliverable is a task × budget inventory of complete, aligned three-arm outputs. E-0001 recorded that the HELMET-200 grid verdict was missing at every budget. [OBS:reviews/R2.md]
- **Power warning.** The most likely outcome is "retain as hypothesized". [OBS:reviews/R1.md]
- **Family weighting.** Family fractions use fixed task weights, not pooled raw wins. [OBS:reviews/R2.md]

## 3. Conflicts (not resolved by argument)

| Conflict | Position A | Position B | Cheapest resolving action | Cost |
|---|---|---|---|---|
| What preservation predicts for the exclusive-win fraction difference | Preservation can coexist with any fraction difference, so it makes no fraction-sign prediction | Preservation predicts that the knapsack's FP16-wrong fraction is below `s0le`'s | The answer follows from the definitions, so no measurement is needed. The prereg drops all fraction-sign predictions for the alternatives (reviewers R1 and R2 agree with A). | 0 |
| Graded tasks | Keep partial credit; graded tasks cannot enter the fraction test | Threshold native metrics at item level | Inventory each task's official correctness rule: binary tasks enter the confirmatory contrasts, graded tasks stay descriptive | Under 1 CPU-hour |
| TREC coarse as a known-answer check | Descriptive only | Must reproduce C-0008 and show the knapsack's FP16-wrong fraction above `s0le`'s | Replaced with an exact check: TREC coarse aggregates recomputed from stored archive outputs must equal the archive's stored aggregates. Aggregate accuracy cannot establish the fraction ordering (R2), and C-0008 was measured on L40S, not on the A100 archive (R1). | Minutes of CPU |
| Prior on the outcome | No prior stated | Moderate prior that C-0041 fails outside TREC coarse | The diagnostic itself | 0 GPU-h |

## 4. Dropped

- **B's random-compression null (P3).** Fatal by both reviews:
  - It scores benchmarks on L40S, which the charter forbids (benchmarks need A100 or H200).
  - It consumes reserved fresh verdict items.
  - It omits the cost of the FP16 runs it needs.
  - It overlaps with thread T07.
  - It scores only FP16-wrong items, so its spoil rate has no denominator.
  - It is parked below.
- **B's rule "matched-margin symmetry refutes C-0041".** C-0041 predicts enrichment *relative to `s0le`* and sets no lower bound on margin. Symmetry at matched margin does not determine the sign of the exclusive-win fraction difference. (R2, fatal.)
- **B's 25% contribution threshold and its majority prediction.** Neither is in the registered hypothesis, and both are arbitrary cutoffs. (R1, R2.)
- **The claim that every FP16-referenced metric scores a correction as damage.** This overstates the evidence. J is evaluated on separate prose prompts and never observes that specific correction. (R2.)
- **The earlier synthesis's statements that "any FP16-closeness metric penalizes useful changes" and that the primary contrasts distinguish all three explanations.** Both were removed per the checker.

## 5. Ranked shortlist

1. **Archive inventory + three-way exclusive-win decomposition + margin secondary**, in one CPU job, for 0 GPU-hours. It directly evaluates C-0041's registered prediction and falsifier. The secondary analysis tests C-0048 wherever full-label scores exist. The preregistration is below. [INFER]
2. **Parked: a metric-free random-compression null.** It would run only on historical or regenerated items with A100 scoring, and only if item 1 supports C-0041. [INFER]

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0047","kind":"hypothesis","title":"Knapsack wins by preserving FP16-correct answers","statement":"At 5.155 and 5.762 GiB, the knapsack's score advantage over s0le comes from items that FP16 answers correctly and s0le gets wrong, not from items where FP16 is wrong.","status":"hypothesized","evidence":[],"parents":["C-0041"],"predictions":["In the same eligible non-TREC-coarse task family at both 5.155 and 5.762 GiB, the simultaneous 95% lower bound of the knapsack-minus-s0le score contribution from FP16-correct items is above 0 pp and the simultaneous 95% upper bound of the contribution from FP16-wrong items is at or below 0 pp."],"falsified_by":"In every eligible non-TREC-coarse task family, at least one of 5.155 or 5.762 GiB has a simultaneous 95% upper bound at or below 0 pp for the knapsack-minus-s0le score contribution from FP16-correct items.","source":"both"}
{"op":"add","id":"C-0048","kind":"hypothesis","title":"Compression flips close FP16 decisions symmetrically","statement":"On classification items at 5.155 and 5.762 GiB, the knapsack and s0le each correct FP16-wrong items at the same rate as they spoil FP16-correct items with the same absolute FP16 full-label margin between the gold label and the strongest competing label.","status":"hypothesized","evidence":[],"parents":["C-0041"],"predictions":["For both arms, both budgets and every prespecified margin bin with at least 20 items in each FP16 stratum, the simultaneous 90% interval of correction rate minus spoil rate lies within plus or minus 5 percentage points."],"falsified_by":"For some arm, budget and eligible margin bin, the simultaneous 90% interval of correction rate minus spoil rate lies entirely above +5 or entirely below -5 percentage points.","source":"B"}
{"op":"update","id":"C-0041","status":"hypothesized","notes":"Iter-18 synthesis (thread T09): proposed test is a zero-GPU archive decomposition of knapsack and s0le exclusive wins by FP16 correctness at 5.155 and 5.762 GiB; any status change is conditional on an audited result of that experiment."}
```

```refs-jsonl
{"id":"arXiv:2407.09141","title":"Accuracy is Not All You Need"}
```

```matrix-csv
arXiv:2407.09141,"Accuracy is Not All You Need","LLM compression evaluation across benchmarks","Compressed and baseline models scored on identical items","Compression causes correct-to-incorrect and incorrect-to-correct flips even at similar aggregate accuracy","Empirical flip measurements","Aggregate accuracy hides flips","Motivates item-level decomposition of knapsack vs s0le exclusive wins by FP16 correctness"
```

```concept
flowchart LR
  P[same archived prompts] --> F[FP16 reference]
  P --> K[knapsack arm]
  P --> S[s0le arm]
  F --> X["FP16 correct / wrong split (changed: conditioning variable)"]
  K --> W[exclusive wins]
  S --> W
  W --> X
  X --> C["correction vs preservation contributions"]
  F --> M["FP16 full-label margin (secondary)"]
  M --> R[correction vs spoil rate per margin bin]
```

~~~prereg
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
~~~

## Parking lot
- A null distribution of corrections from metric-free random compression. It would run only on historical or regenerated items, with A100 scoring, and only after C-0041 is supported.

```brief
**What changed.** Nothing has been measured yet: the two models' proposals were merged into one zero-GPU archive analysis that can tell "compression fixes FP16's mistakes" apart from "the knapsack keeps FP16's right answers that s0le loses".

**Question.** At the two target memory budgets, 5.155 and 5.762 gibibytes (GiB), is the knapsack allocation's advantage over s0le (the allocation chosen by a prose-fidelity score) partly made of questions the uncompressed 16-bit model (FP16) got wrong?

**Result.** A planned analysis, not a completed result. On stored outputs, take questions only one compressed allocation answered correctly and split them by FP16 correctness. The claim counts as supported only if one task family other than TREC coarse question classification passes at both budgets.

**Why we think so.** The motivation is an earlier observation from the label-renaming comparison at 5.762 GiB: on TREC coarse, the knapsack scored 0.789 accuracy against 0.680 for both FP16 and s0le. A verified paper reports that compression flips individual answers both ways. Everything else is reasoning only.

**What would prove it wrong.** Every eligible family shows the knapsack's share of FP16-wrong wins not above s0le's at one or both budgets.

**Disagreements.** One model wanted a margin-symmetry test to be able to reject the claim. It is now a separate hypothesis that cannot.

**Next.** First, list which aligned three-model outputs exist. Then run the CPU job: 0 GPU-hours, or about 4–8 GPU-hours if an FP16 replay is needed (a guess).
```