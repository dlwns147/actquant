I'm writing the merged synthesis now: both candidates and both reviews are read, along with the relevant ledger claims.

# Synthesis — Iteration 18, Stage S1 (diagnose), thread T09: C-0041 "Compression corrects FP16 reference errors"

## Summary
Both candidates propose the same main experiment, and it needs no GPU. It uses archived outputs from three models on the same questions: the 16-bit floating-point reference model (FP16), the knapsack comparator, and `s0le`, the configuration chosen by the project's prose-fidelity score J. The experiment takes each compressed arm's *exclusive wins* (items that only that arm answers correctly, of the two compressed arms) and splits them by whether FP16 got the item right. Candidate A specifies this most carefully: a synthetic fixture with known answers, contributions that must add back up to the official paired difference, and no binarization of graded scores. Candidate B adds an FP16 decision-margin analysis and an FP16-vs-FP16 determinism check. The reviewers disagree on whether the margin analysis can *refute* C-0041. This merge keeps it as a descriptive secondary readout, not a falsifier. B's third proposal (a random-compression null) is dropped as written because it breaks charter constraints. The main practical unknown is whether all three arms' outputs exist and align in the archive. The first deliverable of the experiment is therefore that inventory. Confidence that the experiment is well-posed is high. Confidence that it will reach a decision, rather than "inconclusive", is low to moderate, because the archive may have gaps and 200-item panels give limited power.

## 1. Convergent (both candidates)
- **Core measurement.** For each task and budget, take the exclusive wins of the knapsack and of `s0le` and count how many had FP16 wrong. Report each arm's FP16-wrong count, its FP16-wrong fraction among its own exclusive wins, and the score contribution of FP16-wrong items, with paired query-cluster bootstrap intervals [INFER]. This directly tests C-0041's registered prediction and falsifier [OBS:knowledge/claims.jsonl].
- **Three competing explanations.** (i) *Reference correction*: the knapsack corrects FP16 errors more often than `s0le` does (C-0041). (ii) *Preservation*: the knapsack wins mainly by keeping FP16-correct answers that `s0le` loses. (iii) *Comparable or symmetric correction*: both arms correct FP16 errors at similar rates. A states this as equal rates; B states it as near-tie flips that any perturbation would produce [INFER].
- **Cost.** The experiment runs on CPU over stored verdict outputs and logits, at 0 GPU-hours if the arms exist [INFER].
- **Scope.** TREC coarse question classification motivated the hypothesis, so it is treated as descriptive only. C-0041 requires the effect in at least one *other* task family, at both target budgets of 5.155 and 5.762 GiB (gibibytes of model memory) [OBS:knowledge/claims.jsonl].
- **Item-level detail.** Keep the generated tokens, and for every discordant item the gold-vs-chosen label scores from stored logit passes where they are comparable [INFER].
- **Motivating fact.** In C-0008 (an L40S label-renaming run on in-context-learning (ICL) classification tasks), TREC coarse accuracy was 0.789 for the knapsack against 0.680 for both FP16 and `s0le` at 5.762 GiB. On TREC fine and Banking77 the knapsack only matched FP16 [OBS:C-0008].

## 2. Divergent (survived review)
- **A: four-item binary fixture through the real join and scorer.** The knapsack gets two exclusive wins on FP16 errors, `s0le` gets one exclusive win on an FP16-correct item, and both arms share one correct answer. Expected FP16-wrong fractions are 2/2 and 0/1. The correction contribution is +50 percentage points (pp), the preservation contribution is −25 pp, and the total is +25 pp. Swapping the arm names must reverse every sign [INFER]. Both reviewers endorsed it.
- **A: additivity check.** The stratum contributions must sum to the official paired difference on the same rows [INFER].
- **A: graded tasks are not binarized.** Report signed contributions separately for FP16 zero, partial and full credit [INFER].
- **A: route recording.** For each win, record whether it came from a label-score reversal (gold overtakes FP16's choice) or from parsing, formatting or later generation. A also notes that the count and contribution measures are algebraically linked, so they are not independent confirmations [INFER].
- **A: cited literature.** *Accuracy is Not All You Need* reports correct↔incorrect flips under compression even when aggregate accuracy is similar [FACT:arXiv:2407.09141]. Both reviewers checked the citation as real and appropriate.
- **B: FP16 margin analysis.** For FP16-wrong items, take FP16's log-odds margin between its wrong answer and gold from the stored logits. Compare the margins of items the knapsack corrects, items `s0le` corrects, and items neither corrects. Also measure spoil rates on FP16-right items at matched margins [INFER]. In this merge it is kept as a **descriptive** readout only (see Conflict 1).
- **B: FP16-vs-FP16 determinism check.** Two stored FP16 passes should produce zero exclusive wins if decoding is deterministic, so any nonzero count measures reference noise [INFER].
- **B: explicit availability check.** List the archive for an FP16 arm on HELMET-200 and LongBench-16K. If none exists, an FP16 verdict pass would cost an estimated 4–8 GPU-h on A100. That figure is a guess, not a measurement [INFER].
- **B: link to C-0039.** A preservation result would strengthen C-0039, the hypothesis that the knapsack's error lies less in answer-discriminating directions [SPEC].
- **Reviewer additions, adopted.** Reviewer 2 asked that the first deliverable be a task × budget inventory of complete, aligned three-arm outputs, because E-0001 (the earlier verdict-coverage audit) found the HELMET-200 grid verdict missing at every budget [OBS:process/directives.md]. Reviewer 2 also asked for per-family × per-budget bounds, for fractions published with their numerators and denominators, and for an explicit rule on how task weights enter family fractions. Reviewer 1 asked that the power limits be stated up front: 200 items per task with simultaneous 95% bounds makes "inconclusive" the most likely outcome [INFER].

## 3. Conflicts
1. **Can the margin analysis refute C-0041?**
   - B and Reviewer 1: equal correction and spoil rates at matched FP16 margin mean the corrections are symmetric near-tie noise, which refutes C-0041.
   - Reviewer 2: C-0041 only predicts enrichment relative to `s0le` and sets no margin floor. Near-tie corrections can still satisfy it. Correction and spoil rates also have different denominators (FP16-wrong items versus FP16-right items).
   - **Cheapest resolution:** no measurement settles this, because it is a question about what the claim says. One ledger edit (zero cost) does: either add a margin condition to C-0041 or keep the margin analysis descriptive. This merge records the near-tie alternative as a separate hypothesis (C-0047) instead of rewriting C-0041.
2. **Is the TREC coarse known-answer check valid?**
   - B: TREC coarse must reproduce f_K > f_S, where f_K and f_S are the FP16-wrong fractions among the knapsack's and `s0le`'s exclusive wins.
   - Reviewer 2: aggregate accuracy cannot imply that ordering. Reviewer 1: C-0008 was measured on L40S while the verdict archive is A100.
   - **Cheapest resolution (0 GPU-h):** compute the TREC coarse three-way table on the matched L40S renaming run (`rename_fp16_1689433.out`), and use only "knapsack net accuracy minus `s0le` net accuracy equals the official difference" as the known answer. The fixture replaces this check as the pipeline test.
3. **Which candidate is preferred?** Reviewer 1 prefers B because of the margin analysis. Reviewer 2 prefers A because of rigour. Both recommend the same merged design (A's specification plus B's margin and availability additions, without B's third proposal), so this conflict does not change the plan.

## 4. Dropped
- **B's third proposal, the random-compression correction null (about 12–20 GPU-h).** Both reviewers found it fatal as written. It scored benchmarks on L40S, but the charter requires A100 or H200. It used up reserved fresh banking77, clinic150 and json_kv verdict items. It left FP16 runs on those items out of the cost. It overlaps with T07's uniform-sampling scope. It sampled only FP16-wrong items, so its spoil rate has no denominator. The idea of a generic-compression correction null is parked (see Parking lot).
- **B's 25% "material share" threshold and its "majority/minority" cells.** These are arbitrary cutoffs that C-0041 does not register, and "share of gain" is unstable when the net advantage is near 0. Contributions are reported in pp of the whole task instead.
- **B's H-pres cell "f_K − f_S < 0".** It is too strong, because preservation only implies that f_K is low. Corrected to "≈ 0 or < 0".
- **B's statement that *every* FP16-referenced metric counts a correction as damage.** Over-claimed: a metric computed on separate prose prompts never sees that item.

## 5. Ranked shortlist
1. **Three-way exclusive-win decomposition with archive inventory (0 GPU-h, CPU).** This combines A's specification, B's determinism and availability checks, and B's margin analysis as a descriptive secondary. It is the only proposal that tests C-0041's registered falsifier directly at no cost.
2. **FP16 verdict pass for any missing families (estimated 4–8 A100 GPU-h).** Run it only if the inventory shows that FP16 is the only missing arm.
3. *(Parked)* A random-compression correction null on regenerated, non-verdict items scored on A100, worth running only if item 1 supports C-0041.

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0046","kind":"hypothesis","title":"Knapsack wins by preserving FP16-correct answers","statement":"At 5.155 and 5.762 GiB on Qwen3-8B 16K, the knapsack's paired advantage over s0le comes mainly from items FP16 answers correctly and s0le gets wrong, not from correcting FP16 errors.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["In the archived three-way item comparison, the summed score contribution of FP16-correct (full-credit) items to the knapsack-minus-s0le difference is positive with a lower bound above 0 in percentage points, while the FP16-wrong contribution is near 0 or negative, in at least one family besides TREC coarse at both target budgets."],"falsified_by":"The FP16-correct stratum contribution to the knapsack-minus-s0le difference has an upper bound at or below 0 percentage points in every eligible family at either target budget.","source":"both"}
{"op":"add","id":"C-0047","kind":"hypothesis","title":"Corrections are symmetric near-tie flips","statement":"Items where a compressed Qwen3-8B configuration answers correctly and FP16 does not are concentrated where FP16's wrong-versus-gold log-odds margin is near zero, and occur at the same matched-margin rate as spoils of FP16-correct items, for both the knapsack and s0le.","status":"hypothesized","evidence":[],"parents":["C-0041"],"predictions":["On classification items with comparable stored full-label scores, the FP16 margin of corrected items is smaller than that of uncorrected FP16-wrong items, and the matched-margin correction rate minus the spoil rate has an interval containing 0 for each arm."],"falsified_by":"For the knapsack, the matched-margin correction rate exceeds the spoil rate with a lower bound above 0, or corrected items have FP16 margins no smaller than uncorrected FP16-wrong items.","source":"B"}
{"op":"update","id":"C-0041","status":"hypothesized","notes":"Iter 18 S1: tested by a 0-GPU-h three-way exclusive-win decomposition (FP16, knapsack, s0le) on archived outputs, preceded by an aligned-output inventory. A matched-margin analysis is descriptive only and does not refute this claim; the near-tie alternative is recorded separately as C-0047, and preservation as C-0046."}
```

```refs-jsonl
{"id":"arXiv:2407.09141","title":"Accuracy is Not All You Need"}
```

```matrix-csv
arXiv:2407.09141,"Accuracy is Not All You Need","LLM compression (quantization etc.) evaluated on benchmarks","Aggregate accuracy hides per-item changes","Compression causes correct-to-incorrect and incorrect-to-correct flips at similar aggregate accuracy","Empirical benchmark measurement","Flips may be near-tie noise rather than systematic","Motivates splitting knapsack-vs-s0le exclusive wins by FP16 correctness (C-0041)"
```

```concept
flowchart LR
  Q[same archived items] --> F[FP16 answer]
  Q --> K[knapsack answer]
  Q --> S[s0le answer]
  K --> X["exclusive wins K vs S"]
  S --> X
  F --> Y["split by FP16 right / wrong (changed)"]
  X --> Y
  Y --> M[fraction, count, pp contribution]
  F --> G["FP16 margin (descriptive)"]
  G --> M
```

~~~prereg
# Preregistration — Three-way exclusive-win decomposition for C-0041

**In plain words:** The knapsack allocation beats `s0le`, the configuration picked by the fidelity score, on several tasks. We test whether the knapsack does this by fixing questions the uncompressed FP16 model gets wrong (C-0041), or by keeping answers FP16 already gets right (C-0046). If it fixes FP16 errors, any search metric that measures closeness to FP16 penalizes useful changes. If it preserves correct answers, FP16-referenced metrics point in the right direction but weight the wrong items.

- Type: diagnostic
- Target claims: C-0041, C-0046, C-0047
- Depends on: none
- Question: Among items that only one of the knapsack and `s0le` answers correctly at 5.155 and 5.762 GiB, is the knapsack's share of FP16-wrong items larger than `s0le`'s, in at least one task family besides TREC coarse?

## Machine-readable predictions
```predictions
- claim: C-0041
  metric: fp16_wrong_fraction_diff_lower_bound
  group: knapsack_minus_s0le
  direction: above
  threshold: 0.0
  why: "A positive simultaneous 95% lower bound for the knapsack-minus-s0le FP16-wrong fraction, in the same non-TREC-coarse family at both target budgets, supports reference correction."
- claim: C-0046
  metric: fp16_correct_contribution_pp_lower_bound
  group: knapsack_minus_s0le
  direction: above
  threshold: 0.0
  why: "A positive lower bound for the score contribution of FP16-correct items (percentage points of the whole task) means the knapsack wins by preserving FP16-correct answers."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| Reference correction (C-0041) | In some non-TREC-coarse family at both budgets, the knapsack's FP16-wrong fraction, count and pp contribution all exceed `s0le`'s, with positive lower bounds | The fraction difference is not above 0 within the interval in every eligible family |
| Preservation (C-0046) | The FP16-correct stratum contribution is positive and the FP16-wrong contribution is ≈ 0 or negative; f_K − f_S ≈ 0 or < 0 | The FP16-correct contribution is ≤ 0 |
| Symmetric near-tie flips (C-0047), descriptive | Corrected items have small FP16 margins; matched-margin correction rate ≈ spoil rate for both arms; f_K − f_S ≈ 0 | Knapsack corrections occur at larger margins, or its correction rate exceeds its spoil rate |

## Design
- Manipulated variable: none. This is an observational split of archived outputs by arm (knapsack vs `s0le`) and by FP16 correctness.
- Controlled variables: identical prompts (checked by prompt hash), reference answers, decoding settings, official scorers, task weights, and the same GPU type (A100) for every arm within a comparison.
- Step 0, inventory (first deliverable): a task × budget table showing which of FP16, knapsack and `s0le` have complete, aligned verdict outputs and comparable logits under `search/save/awq_table/*/m_helmet200_a100`, `m_lb16k_a100` and `search/save/logit/`. Any missing arm or failed alignment makes that cell "unavailable"; nothing is imputed. If only FP16 is missing, stop and report; an A100 FP16 pass is then queued as a separate experiment.
- Strongest simple baseline: the official knapsack-minus-`s0le` paired difference, which the stratum contributions must reproduce exactly.
- Model / data: Qwen3-8B 16K historical panel (HELMET-200 and LongBench-16K). Primary budgets are 5.155 and 5.762 GiB; 4.548 and 5.357 GiB are descriptive. No fresh verdict items are used.
- Seeds: archived runs only. Run and seed counts are taken from the manifests. Uncertainty comes from a query-cluster bootstrap (2000 resamples) that resamples unique query clusters jointly across arms, across tasks that share queries, and across budgets. Clusters follow E-0001's deduplication.
- Known-answer / sanity tests:
  1. A's four-item fixture through the real join and scorer must give fractions 2/2 and 0/1 and contributions of +50 / −25 / +25 pp, with every sign reversing when the arm names are swapped.
  2. On real data, the stratum contributions must sum to the official paired difference on the same rows (tolerance 1e-9).
  3. If two FP16 passes exist, their mutual exclusive wins are reported; with deterministic decoding they must be 0.
  4. TREC coarse is computed on the matched L40S renaming run only as a descriptive row, not as a pass/fail check.

  Any failed check from 1 or 2 makes the outcome inconclusive.

## Metrics
- Primary, per task and per family (task weights are the official ones; family fractions average task fractions under those weights; raw numerators and denominators are always published):
  - each arm's FP16-wrong exclusive-win count;
  - each arm's FP16-wrong fraction among its own exclusive wins;
  - the knapsack-minus-`s0le` contribution in pp of the whole task, split into FP16 zero, partial and full credit. Graded tasks are not binarized; the fraction test applies only to tasks with an official binary correctness rule.
- Secondary:
  - route per discordant item (label-score reversal, formatting or parse, other, unknown);
  - FP16 full-label log-odds margin (gold vs FP16's choice; not first-token) for corrected, spoiled and untouched items, with matched-margin correction and spoil rates per arm. This is descriptive only and is never used to refute C-0041.

## Decision rule (outcome → next action)
Simultaneous 95% bounds are taken over eligible families × 2 budgets × directional contrasts. Expected power is low (about 200 items per task), so "inconclusive" is the most likely outcome.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Fraction, count and contribution contrasts all have positive lower bounds in the same non-TREC-coarse family at both budgets; fixture and additivity checks pass | Reference correction on the historical panel | C-0041 → supported (pending audit) | S2/S3: reference-free search metrics (raise C-0042) |
| Fraction difference not above 0 in every eligible family, coverage spans the intended families | Registered falsifier met | C-0041 → refuted | Report; TREC coarse stays with T01/T02 |
| FP16-correct contribution has a positive lower bound and FP16-wrong contribution ≤ 0 | Preservation | C-0046 → supported | Inform C-0039 thread |
| Intervals span 0, arms are missing, or a sanity check fails | Inconclusive | No change; the missing comparisons are named | S1, or an A100 FP16 pass if only FP16 is missing |

Per-budget bounds are reported, so a positive result at one budget remains visible even if the other budget is inconclusive.

## Budget
- Max GPU-hours: 0 (CPU job: `--gpus 0`, partition cpu-max10, qos nogpu, 32G)
- Max wall-clock: 6 h

## Pseudocode
```
inv = inventory(arms=[fp16,knap,s0le], tasks, budgets)          # prompt-hash + scorer alignment first
assert fixture_ok(join, scorer)                                  # 2/2, 0/1, +50/-25/+25, sign swap
for (task,b) in inv.complete:
    rows = align(fp16,knap,s0le)
    exK = rows[knap>s0le]; exS = rows[s0le>knap]                 # binary; graded -> stratum contributions
    fK = mean(fp16_wrong[exK]); fS = mean(fp16_wrong[exS])
    contrib = {stratum: 100*sum(score_k - score_s | fp16_stratum)/N}
    assert sum(contrib) == official_diff(task,b)
    margins = fp16_fulllabel_logodds(rows) if logits_comparable
bootstrap over query clusters jointly (tasks, budgets, arms); simultaneous 95% bounds
write metrics.json (per task, family, budget; numerators/denominators)
```
~~~

## Why the top proposal beats the others
The decomposition costs 0 GPU-hours, uses no reserved fresh items, and tests C-0041's registered falsifier directly. Reference correction, preservation and symmetric flips predict different signs for its contrasts. The margin readout comes from the same job at no extra cost. The FP16 replay and the random null only make sense once the inventory and this result are known [INFER].

**Parking lot.** A random-compression correction null scored on A100 using regenerated, non-verdict items (coordinate with T07). A reference-free decision metric, which becomes relevant if C-0041 is supported.

~~~brief
**What changed.** The hypothesis that compression "fixes" the uncompressed model's mistakes (C-0041) now has a concrete zero-GPU test and two named alternatives: the knapsack preserves answers the reference already gets right (C-0046), or the "fixes" are coin-flip changes on near-tied answers (C-0047).
**Question.** When the knapsack allocation beats the fidelity-selected configuration s0le, is it because it corrects questions the 16-bit reference model (FP16) gets wrong?
**Result.** One CPU-only experiment on archived outputs. It first lists which tasks and budgets have aligned outputs from all three models. Then, for items only one compressed model gets right, it counts how often FP16 was wrong and how many points of the score difference those items account for. A small synthetic test with known answers checks the code first.
**Why we think so.** Reasoning only. The motivating fact is one observation: on TREC coarse question classification, the knapsack scored 0.789 accuracy against 0.680 for FP16. A verified paper reports that compression flips individual answers in both directions.
**What would prove it wrong.** In every task family other than TREC coarse, the knapsack's exclusive wins are no more often FP16 errors than s0le's are.
**Disagreements.** Both models and both reviews agree on the main test. One reviewer would treat equal "fix" and "break" rates on near-tied answers as refuting the hypothesis, and the other would not. The merge reports that comparison only descriptively.
**Next.** Run the decomposition, at 0 GPU-hours and a few CPU hours. If the archive lacks only the FP16 outputs, one FP16 run costs an estimated 4–8 A100 GPU-hours. "Inconclusive" is a likely outcome, because each task has only about 200 items.
~~~