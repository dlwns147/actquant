# Synthesis: iteration 28, thread T11 (C-0042, answer stability under shuffling), stage S1 (diagnose)

## Summary
Both candidates target C-0042. That hypothesis says the benchmark ranking of compressed Qwen3-8B configurations follows how often each configuration repeats its own answer when demonstrations or documents are shuffled in ways that leave the correct answer unchanged. It uses no 16-bit (FP16) reference.

E-0012 is an experiment that has been running since iteration 15 and targets C-0042. The candidates differ on how to treat it:
- Candidate A adds a zero-GPU analysis of E-0012's saved outputs.
- Candidate B proposes three new GPU experiments and never mentions E-0012.

Both reviewers prefer A. However, E-0012's locked protocol and output schema are not in the bundle, so nobody can yet say exactly what it measures. This synthesis therefore makes reading that protocol the first action. It folds B's rival explanations into the analysis of E-0012's outputs, and it keeps B's historical-item and pool experiments as gated follow-ups. Confidence in every hypothesis here is reasoning only: no measurement of shuffle agreement exists yet.

Terms used throughout:
- **Knapsack**: the unchanged MCKP baseline (multiple-choice knapsack over per-layer FP16-referenced sensitivities).
- **s0le**: the project's existing J-search pick.
- **J**: token-averaged Jensen–Shannon divergence to FP16 on 16 gov_report documents. Lower J is better.
- **Agreement**: the share of shuffle pairs giving the same answer.
- **Archived verdict, knapsack minus s0le** (8-family macro, paired 95% confidence interval, CI):

| Budget (GiB) | Knapsack minus s0le | 95% CI |
|---|---|---|
| 4.548 | −1.31 | [−2.62, +0.04] |
| 5.155 | +0.87 | [+0.11, +1.60] |
| 5.357 | −0.74 | [−1.40, −0.07] |
| 5.762 | +1.06 | [+0.38, +1.75] |

[OBS:CHARTER.md]

## 1. Convergent (both candidates; agreement is not evidence)
- **C-0042 is the target, and its locked decision rule applies.** The ranking prediction is that the knapsack has higher agreement than s0le at 5.155 and 5.762 GiB and lower at 4.548 and 5.357 GiB. It is falsified if agreement orders the two arms opposite to the archived verdict sign at two or more of the four budgets, or if every arm's agreement exceeds 0.98. [OBS:knowledge/claims.jsonl]
- **The motivating observation is about answer identity, not first-token rank.** At 5.762 GiB on the four HELMET in-context-learning (ICL) tasks, both arms have a gold first-token top-1 *rate* of 1.000, meaning the gold first token ranked first on every measured item. Yet 38 items are correct only for the knapsack and 5 only for s0le. The decision therefore lies in which full answer is produced. [OBS:CHARTER.md]
  - Both candidates propose inspecting saved probabilities to see how close those decisions are:
    - A proposes the gold-minus-repeated-wrong logit gap at the first token where the two answers diverge.
    - B proposes the per-shuffle logit gap between the top answer and the runner-up.
  - Neither reading can be taken from the archive yet; each needs E-0012's saved logits. [INFER]
- **Per-budget reporting with uncertainty.** Both want results reported per budget and per task, with paired resampling over items. [INFER]

## 2. Divergent (one candidate only, survived review)
**From A:**
- **A1. Decompose agreement into what is repeated.** Each shuffle pair is classified as same-correct, same-wrong, different, or invalid-output-present. Both explanations can produce identical agreement rates, so this split distinguishes stability on the correct answer from persistence of a wrong answer. [INFER]
  - The known-answer fixture has gold `A`. Outputs `A,A,B` and `B,B,A` both give one agreeing pair out of three, but only the first repeats the correct answer. [INFER]
  - Reviewer caveat (R1): with one gold answer, an item with k correct outputs among m shuffles has exactly k(k−1)/[m(m−1)] same-correct pairs. Same-correct share is therefore fixed by accuracy. The components account for an agreement difference; they cannot establish that stability caused wins. Per-item accuracy must be reported alongside them. [INFER]
- **A2. Weighting and resampling.** Average within each item first, so items with many permutations do not dominate. Then bootstrap whole original items, keeping both arms and all permutations. [INFER]
- **A3. Scoring audit.** If the generated tokens encode the correct answer but the parser records an error, that comparison needs a scoring audit before it can support either explanation. [INFER]
- **A4. The 4.548 GiB interval crosses zero.** A matching sign at 4.548 GiB is weak evidence. Matching the recorded sign is not the same as showing a reproducible advantage. [OBS:CHARTER.md] Reviewer R2 endorsed this point.
- **A5. Literature.** Lu et al. show that reordering the same demonstrations changes few-shot classification performance. They say nothing about compression. *Fantastically Ordered Prompts and Where to Find Them* [FACT:arXiv:2104.08786]. Reviewer R2 verified this citation in-session.

**From B:**
- **B1. H-fid (fidelity confound).** Shuffle agreement may only re-read FP16 fidelity. Every FP16-fidelity reading on prose so far has ranked the knapsack below s0le at 5.155 and 5.762 GiB, where the knapsack wins. [OBS:CHARTER.md] Both reviewers call this the most important rival.
- **B2. H-pos (position, not identity).** The instability may come only from where the gold document sits, which would be a KV-cache retrieval effect. If so, document shuffles separate the arms and demonstration shuffles do not. Gold position is stratified into quintiles. This links to C-0043 (compressed keys collide in retrieval). [SPEC]
- **B3. Historical-item mechanism check.** Rerun the archived discordant ICL and retrieval-augmented generation (RAG) items under answer-preserving shuffles. Verdict items may be used only as labelled diagnosis, which the charter allows. Two reviewer fixes are adopted in the prereg below:
  - Comparing s0le's stability on its losses against items both arms answer correctly is confounded by difficulty (R2). The primary comparison is therefore paired, same-item, within correctness strata.
  - FP16-error correction and shuffle instability can co-occur, so both are reported on the same items (R1).
- **B4. Pool generalization.** Does agreement rank uniformly sampled, knapsack-independent configurations beyond the single knapsack-versus-s0le pair? The scores come from E-0013 (T07's uniform feasible sample scored on the fresh six-task panel), and J serves as comparator. Both reviewers say only this test could promote shuffle agreement toward a search metric. [INFER]
- **B5. Damaged-arm reading.** Use a uniform 2-bit KV-cache configuration as a reading.
  - R2 endorsed it as a known-answer check.
  - R1 showed that requiring its agreement to fall below FP16 is invalid: a damaged model can repeat the same wrong answer on every shuffle.
  - It is kept only as a reported reading, decomposed as in A1, not as a pass/fail gate. [INFER]
- **B6. Nearest previous attempts** (checked against the project ledger by R2):
  - R14 NL: self-noise nonlinearity index that perturbed weights; closed before running.
  - PERM: spectral permutation control; descriptive only, with mean concordance 0.47.
  - FD: first divergence from teacher text; FP16-referenced and did not replicate.
  - C-0042 perturbs inputs with the answer fixed and uses no reference, so it repeats none of these. [OBS:context/LEDGER.md]
- **B7. Safeguard for any future synthetic rerun.** Making the generator harder until FP16 stops saturating would make the ceiling falsifier impossible to trigger (R2). Any difficulty rule must use FP16 only, be fixed before tuning, and report saturation instead of hiding it.

## 3. Conflicts (not resolved here)
| Conflict | A | B | Cheapest resolving action and cost |
|---|---|---|---|
| Is a new GPU probe needed for the four-budget ranking test? | No. E-0012 already tests it; analyse its outputs. | Yes. Run a new synthetic probe, about 20 GPU-hours (GPU-h). R1 recounts it as 17,280 prompt evaluations, about 33.6 GPU-h, or 36.6 with controls, at B's unmeasured 7 s per pass. | Read E-0012's locked preregistration and output schema: which generators, budgets, arms and saved fields exist. About 15 minutes, 0 GPU-h. A failed analysis fixture means repairing analysis code. Only a demonstrated coverage or logging gap (a missing budget, arm, generator, item-level row, FP16-aligned answer or document position) justifies reconsidering a GPU rerun. |
| Damaged-arm sanity check | (not proposed) | Must have lower agreement than FP16. | No measurement needed: the reviewers' logic above applies. Report it as a decomposed reading. |

## 4. Dropped
- **B's top proposal as an immediate launch.** Both reviewers flagged it as fatal for the ranking: it would launch a four-budget probe on a claim that E-0012 already targets, without checking what E-0012 leaves unmeasured. Exact duplication is unverified because E-0012's protocol is not in the bundle. It is therefore deferred, not killed. It revives only if the E-0012 inspection shows a coverage or logging gap, and then with B7 and R1's corrected cost.
- **B's reading of the 5.762 GiB tie as equal confidence.** B read the gold first-token top-1 rate of 1.000 as a token probability of 1.000. A top-1 rate does not bound probability, so no conclusion about confidence follows (R1). The proposed inspection of saved probabilities stays.
- **B's determinism check** (one order run twice must give 1.000) is near-tautological under greedy decoding (R2). It is kept only as a pipeline smoke test.
- **B's "partial correlation with FP16 match across items, clearly nonzero."** It was underspecified (R1, R2) and is replaced by the item-level adjustment model in prereg 1.

## 5. Ranked shortlist
1. **Inspect E-0012, then decompose its agreement** (prereg 1, 0 GPU-h). This is the only step that is free, adds no duplicate run, and discriminates the four rival explanations: same-correct stability, repeated wrong answers (C-0050), FP16 fidelity (C-0049) and document position (C-0051).
2. **Historical-item shuffle check** (prereg 2, about 14 GPU-h on A100). It links stability to the actual archived wins, compared within correctness strata on the same items. It runs only if E-0012 does not falsify C-0042.
3. **Pool rank test** (prereg 3, up to 64 GPU-h on L40S). It is the only test that bears on agreement as a search metric. It waits for E-0012 and E-0013 and runs only if E-0012 does not falsify C-0042.

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0042","status":"hypothesized","notes":"Iteration 28 (thread T11): the ranking test is E-0012's locked rule (falsified by opposite knapsack-vs-s0le order at two or more of 4.548, 5.155, 5.357 and 5.762 GiB, or agreement above 0.98 in every arm); the 4.548 GiB archived interval crosses zero, so a matching sign there is weak. Proposed follow-ups decompose agreement (C-0049, C-0050, C-0051), check archived discordant items (C-0053) and test a uniform pool (C-0052); these bear on mechanism or generalization and do not change the ranking decision."}
{"op":"add","id":"C-0049","kind":"hypothesis","title":"Shuffle agreement gap re-reads FP16 fidelity","statement":"On E-0012's synthetic shuffle prompts, the difference in shuffle agreement between the knapsack baseline (multiple-choice knapsack over FP16-referenced per-layer sensitivities, used unchanged) and s0le (the project's J-search pick) at 5.155 and 5.762 GiB is explained by each arm's rate of matching the 16-bit (FP16) model's answer on the same shuffles.","status":"hypothesized","evidence":[],"parents":["C-0042"],"predictions":["At each of 5.155 and 5.762 GiB, the unadjusted knapsack-minus-s0le agreement difference and the knapsack-minus-s0le FP16-match difference both have 95% item-bootstrap intervals excluding zero with the same sign, the slope of item-level agreement difference on item-level FP16-match difference has a 95% interval above zero, and the intercept (agreement difference at zero FP16-match difference) has a 95% interval inside plus or minus 0.01 agreement."],"falsified_by":"At either target budget the intercept's 95% interval excludes zero with the same sign as the unadjusted agreement difference and its point estimate is at least half the unadjusted difference, showing that agreement carries a knapsack-versus-s0le gap beyond FP16 matching.","source":"B"}
{"op":"add","id":"C-0050","kind":"hypothesis","title":"Repeated wrong answers carry agreement excess","statement":"On E-0012's synthetic shuffle prompts at 5.155 and 5.762 GiB, the excess shuffle agreement of the more stable of the knapsack baseline and s0le (the J-search pick) comes from repeating the same wrong answer across shuffles, not from repeating the correct answer.","status":"hypothesized","evidence":[],"parents":["C-0042"],"predictions":["At each target budget where the original agreement difference has a 95% interval excluding zero, the more stable arm's excess of same-wrong pair share (all pairs as denominator) has a 95% lower bound above zero, the excess same-wrong share minus excess same-correct share has a 95% interval above zero, and the more stable arm's mean per-shuffle accuracy is not higher (95% interval of the accuracy difference includes or lies below zero)."],"falsified_by":"At both target budgets the more stable arm's excess same-correct share minus excess same-wrong share has a 95% interval above zero.","source":"A"}
{"op":"add","id":"C-0051","kind":"hypothesis","title":"Agreement gap concentrated by gold-document position","statement":"On E-0012's synthetic prompts, the knapsack-minus-s0le shuffle agreement difference (knapsack = unchanged MCKP baseline, s0le = J-search pick) arises from document-order shuffles and depends on the gold document's position quintile, while demonstration-order shuffles show no arm difference.","status":"hypothesized","evidence":[],"parents":["C-0042","C-0043"],"predictions":["At 5.155 and 5.762 GiB, the generator contrast (agreement difference on document-lookup items minus agreement difference on demonstration items) has a 95% interval excluding zero, the demonstration-generator agreement difference has a 95% interval inside plus or minus 0.01, and the middle-quintile (2-4) minus edge-quintile (1 and 5) agreement difference on document-lookup items has a 95% interval excluding zero."],"falsified_by":"At both target budgets the demonstration-generator knapsack-minus-s0le agreement difference has a 95% interval excluding zero with the same sign as the document-generator difference, or the generator contrast's 95% interval lies inside plus or minus 0.01.","source":"B"}
{"op":"add","id":"C-0052","kind":"hypothesis","title":"Shuffle agreement ranks a uniform configuration pool","statement":"Among uniformly sampled memory-feasible Qwen3-8B 16K configurations at 5.155 and 5.762 GiB (E-0013's pool, independent of the knapsack), a configuration's synthetic shuffle agreement rank-correlates positively with its fresh six-task verdict score, and more strongly than negative J (token-averaged JSD to FP16 on 16 gov_report documents, lower is better).","status":"hypothesized","evidence":[],"parents":["C-0042"],"predictions":["The mean over the two budgets of the within-budget Spearman correlation between agreement and six-task verdict score has a 95% bootstrap lower bound above zero, both within-budget correlations are positive, and the mean correlation minus the mean Spearman correlation between negative J and verdict score has a 95% lower bound above zero."],"falsified_by":"The mean agreement-verdict Spearman correlation has a 95% upper bound at or below zero, or its excess over the negative-J correlation has a 95% upper bound at or below zero, or agreement is saturated (fewer than three distinct values among configurations at a budget, or every configuration above 0.98).","source":"B"}
{"op":"add","id":"C-0053","kind":"hypothesis","title":"Archived winner more shuffle-stable on same items","statement":"On archived HELMET ICL and RAG verdict items rerun under answer-preserving shuffles at 5.155 and 5.762 GiB, the knapsack baseline (unchanged MCKP comparator) has higher shuffle agreement than s0le (the J-search pick) on the same items within each original-correctness stratum, so its archived wins coincide with greater intrinsic stability.","status":"hypothesized","evidence":[],"parents":["C-0042"],"predictions":["At both 5.155 and 5.762 GiB, the paired knapsack-minus-s0le agreement difference on items both arms originally answered wrongly and on a random sample of items both answered correctly each has a 95% item-bootstrap interval above zero."],"falsified_by":"At either target budget the paired knapsack-minus-s0le agreement difference in the both-wrong stratum or the both-correct stratum has a 95% interval at or below zero.","source":"B"}
```

```refs-jsonl
{"id":"arXiv:2104.08786","title":"Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity"}
```

```matrix-csv
arXiv:2104.08786,"Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity","few-shot in-context classification, GPT-family models","fixed demonstration set, only order varies","demonstration order changes predictions and accuracy","empirical benchmark study","no compression; no statement about which model variant is more order-stable","motivates shuffle agreement as a per-configuration property for C-0042; does not show it tracks compression quality"
```

```concept
flowchart LR
  G[synthetic items from E-0012] --> S["demo / document order (changed)"]
  S --> K[knapsack arm]
  S --> L[s0le arm]
  S --> F[FP16 reference]
  K --> P[pairs of shuffled answers]
  L --> P
  P --> D["same-correct / same-wrong / different / invalid"]
  F --> M[FP16-match adjustment]
  D --> R[ranking test vs archived sign]
  D --> X[mechanism: C-0049 C-0050 C-0051]
  M --> X
```

~~~prereg
# Preregistration — Agreement decomposition of E-0012 shuffle outputs

**In plain words:** E-0012 already measures how often two compressed configurations repeat their own answers when prompt order is shuffled. Before any new GPU run, we read its protocol and break its agreement into four parts: correct answer repeated, wrong answer repeated, different answers, and invalid output. We also check whether the difference merely tracks agreement with the 16-bit model or depends on document position. This tells us why one configuration is more stable. It does not change E-0012's own ranking decision.

- Type: diagnostic
- Target claims: C-0049, C-0050, C-0051 (mechanism); C-0042 is decided by E-0012's locked rule, not here
- Depends on: E-0012
- Question: Is the knapsack-minus-s0le shuffle agreement difference carried by repeated correct answers, repeated wrong answers, FP16 matching, or gold-document position?

## Step 0 (first action, before any analysis)
1. Read E-0012's locked prereg and output schema. Record the following:
   - generators;
   - budgets present (of 4.548, 5.155, 5.357, 5.762 GiB);
   - arms (knapsack, s0le, FP16, any damaged arm);
   - items and shuffles per item, and seeds;
   - whether rows include original item id, permutation id, raw generated tokens, parsed answer, order-invariant gold answer, FP16 answer on the same permutation, gold-document position, and logits.
2. Coverage rules:
   - A missing field disables only the analyses gated on it (see the gates below).
   - A missing budget, arm, generator or item-level row is a **coverage gap**. It is recorded, and the thread returns to S1 to consider a rerun at R1's recounted cost (about 37 GPU-h for B's design), with safeguard B7.
   - A failed fixture is an analysis-code bug. It is fixed, and is never a reason to rerun the GPU job.

## Machine-readable predictions
```predictions
- claim: C-0050
  metric: sw_minus_sc_excess_5762
  group: more_stable_arm_minus_other_5762
  direction: above
  threshold: 0.0
  why: "At 5.762 GiB, a positive excess of same-wrong over same-correct pair share in the more stable arm means its extra agreement comes from repeating wrong answers."
- claim: C-0050
  metric: sw_minus_sc_excess_5155
  group: more_stable_arm_minus_other_5155
  direction: above
  threshold: 0.0
  why: "At 5.155 GiB, a positive excess of same-wrong over same-correct pair share in the more stable arm means its extra agreement comes from repeating wrong answers."
- claim: C-0049
  metric: abs_adjusted_intercept_5762
  group: knapsack_minus_s0le_5762
  direction: below
  threshold: 0.01
  why: "At 5.762 GiB, an agreement gap that falls below 0.01 after adjusting for FP16-answer matching means the gap is explained by fidelity to the 16-bit model."
- claim: C-0049
  metric: abs_adjusted_intercept_5155
  group: knapsack_minus_s0le_5155
  direction: below
  threshold: 0.01
  why: "At 5.155 GiB, an agreement gap that falls below 0.01 after adjusting for FP16-answer matching means the gap is explained by fidelity to the 16-bit model."
- claim: C-0051
  metric: abs_demo_generator_delta_5762
  group: knapsack_minus_s0le_5762
  direction: below
  threshold: 0.01
  why: "At 5.762 GiB, no arm difference under demonstration-order shuffles means any agreement gap comes from document position, not answer identity."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| Stability on the correct answer (the mechanism C-0042 implies) | The archived winner's excess agreement is mostly in same-correct pairs. | The excess is in same-wrong pairs, different pairs, or a denominator (invalid) effect. |
| C-0050, repeated wrong answers | The excess same-wrong share has a lower bound above 0 and exceeds the excess same-correct share; the more stable arm's accuracy is not higher. | The excess same-correct share exceeds the same-wrong share at both targets. |
| C-0049, FP16 fidelity | Unadjusted agreement and FP16-match differences share a sign (both intervals exclude 0); the slope is above 0; the intercept lies within ±0.01. | The intercept excludes 0, same sign, at least half the unadjusted gap. |
| C-0051, document position | The gap appears on document shuffles only and differs between middle and edge quintiles. | The demonstration-generator gap has the same sign and excludes 0. |

## Design
- **Manipulated variable:** none new. Shuffle order is E-0012's.
- **Controlled:** identical items, permutations and parser across arms.
- **Unit and weights:**
  - For each item i, arm a and budget b, take all unordered pairs of the m_i shuffles. Each pair is exactly one of:
    - SC: both valid, same answer, correct;
    - SW: both valid, same answer, wrong;
    - D: both valid, different answers;
    - INV: at least one output invalid under E-0012's original parser.
  - Per-item shares satisfy SC + SW + D + INV = 1. Items are equal-weighted, as in A2.
  - INV is further split into INV_same (both invalid, identical normalized string) and INV_other.
- **Reconstructing E-0012's agreement statistic:**
  - If E-0012 excludes pairs containing an invalid output, its numerator share is SC + SW and its denominator share is 1 − INV.
  - If it counts identical invalid outputs as agreement, the numerator is SC + SW + INV_same and the denominator is 1.
  - The convention is read in Step 0. The reconstruction must reproduce E-0012's reported agreement per arm and budget to within 1e-9, using E-0012's own item weighting.
  - The additive decomposition uses all pairs as denominator: Δ(SC + SW) is the numerator change. Δ(1 − INV) is reported separately. If its interval excludes 0, part of the original difference is a denominator effect.
- **Paired comparison:** all differences are knapsack minus s0le, on identical items. 2000 bootstrap resamples of whole original items, keeping both arms and all permutations; 95% percentile intervals.
- **C-0050 (gated on raw generated tokens and gold answers):**
  - The "more stable arm" at a budget is the arm with higher original agreement, with the interval excluding 0.
  - Primary: the excess SW share, and the excess SW minus excess SC, both unconditional with all pairs as denominator.
  - Accuracy condition: mean per-shuffle accuracy difference.
  - Secondary only: P(same | both valid and wrong). It is defined only on items with at least two valid wrong outputs in that arm. The paired version uses only items meeting this in both arms; the eligible count is reported.
  - A higher conditional repeat rate alongside a lower unconditional SW share does not support C-0050.
- **C-0049 (gated on FP16 answers aligned to the same item and permutation):**
  - fid_ia is the share of shuffles where arm a's parsed answer equals FP16's parsed answer on the same permutation.
  - Fit the item-level ordinary least squares model Δagree_i = β0 + β1·Δfid_i + e_i, with intervals from the same item bootstrap.
  - A β0 interval containing 0 but wider than ±0.01 is **inconclusive (low precision)**, not support.
- **C-0051 (gated on saved gold-document positions and both generators):**
  - Each shuffle's gold position goes into one of five quintiles.
  - A pair whose two shuffles share a quintile counts with weight 1 in that quintile. A pair spanning two quintiles counts with weight ½ in each.
  - Position profile: Δagree(q) for q = 1..5. Middle-versus-edge contrast: mean of quintiles 2–4 minus mean of 1 and 5.
  - Generator contrast: Δagree(document generator) − Δagree(demonstration generator). The two item sets are independent, so each is bootstrapped separately and the draws are differenced.
  - Separate significance in each generator is not used as evidence of a difference between them.
- **Reporting:**
  - Per synthetic task and per budget, at all four budgets, beside the archived per-task verdicts. Task-level signs are reported separately from the one-sign-per-budget ledger decision.
  - Raw tokens for repeated wrong or invalid outputs.
  - The logit readings (A and B), where logits exist:
    - gold-minus-repeated-wrong logit gap at the first divergent token;
    - per-shuffle top-minus-runner-up gap;
    - unavailable readings marked explicitly.
  - Items where the tokens encode the correct answer but the parser says wrong are flagged for a scoring audit and listed.
  - Any damaged arm: its decomposition is reported, with no pass/fail.
- **Seeds:** E-0012's shuffle seeds; bootstrap seed fixed at 0.
- **Known-answer tests (must pass before reading real data):**
  1. Gold A; outputs A,A,B give SC = 1/3, SW = 0, D = 2/3. Outputs B,B,A give SC = 0, SW = 1/3, D = 2/3. Both have agreement 1/3. The results must not change when row order is reversed.
  2. An item with outputs A, INV, INV must reproduce both parser conventions.
  3. Planted FP16 fixture: set Δagree_i = Δfid_i exactly; the fit must return β1 = 1 and β0 = 0.

## Metrics
- **Primary:**
  - Per budget: the SW-minus-SC excess for the more stable arm, the FP16-adjusted intercept β0, and the generator contrast.
- **Secondary:**
  - SC, SW, D and INV components and the denominator change;
  - accuracy;
  - the conditional repeat rate;
  - quintile profile;
  - logit gaps.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| E-0012's ranking test (applied in its own S8) | Decides C-0042 only | Per E-0012's locked rule | S8 of E-0012 |
| At both targets, excess SW − SC above 0, excess SW lower bound above 0, accuracy condition holds | The extra agreement is persistent error | C-0050 proposed supported (needs audit); C-0042's mechanism qualified even if its ranking passes | S8 |
| At both targets, excess SC − SW above 0 | The extra agreement is correct-answer stability | C-0050 proposed refuted | S8 |
| Mixed across budgets, intervals overlapping 0, or the accuracy condition fails | Mechanism unresolved | C-0050 unchanged | S8, noted |
| Unadjusted signs match and are significant, β1 > 0, β0 within ±0.01 at both targets | The gap is FP16 fidelity again | C-0049 proposed supported | S8 |
| β0 excludes 0 with the same sign as the unadjusted gap and is at least half of it, at either target | Agreement carries non-fidelity signal | C-0049 proposed refuted | S8 |
| β0 interval contains 0 but is wider than ±0.01, or the unadjusted difference is not significant | Too imprecise | C-0049 unchanged | S8 |
| Generator contrast, demonstration-equivalence and middle-versus-edge criteria all met at both targets | Position effect | C-0051 proposed supported; pointer to C-0043 | S8 |
| A required field is missing | Not estimable for that claim | Unchanged | S8 records the gap |
| Coverage gap (budget, arm, generator, item rows) | E-0012 cannot answer it | Unchanged | S1, consider a rerun |

## Budget
- Max GPU-hours: 0. CPU only, run through the CPU job route.
- Max wall-clock: 4 h after E-0012's outputs exist.

## Pseudocode
```
schema = read_locked(E0012.prereg, E0012.output_schema); log_gaps(schema)
assert fixtures_pass(decompose, reconstruct, fit_fid)
for b in budgets_present:
  for arm in [knapsack, s0le, (damaged)]:
    per_item[arm,b] = decompose_pairs(rows[arm,b], parser=E0012.parser)   # SC, SW, D, INV, INV_same
    assert reconstruct(per_item[arm,b], E0012.convention) == E0012.agreement[arm,b] ± 1e-9
  boot = item_bootstrap(paired(per_item[knapsack,b], per_item[s0le,b]), B=2000, seed=0)
  report(Δ components, Δaccuracy, conditional_repeat(eligible≥2 wrong in both))
  if schema.has_fp16_aligned: fit Δagree_i ~ Δfid_i ; report β0, β1 intervals
  if schema.has_positions and both generators: quintile_profile(half-weight split), generator_contrast(independent boot)
  logit_gaps_if_available(); flag_parser_token_mismatch()
apply decision table per claim, per budget; per-task tables with tokens
```
~~~

~~~prereg
# Preregistration — Shuffle stability on archived discordant verdict items

**In plain words:** We rerun archived ICL and retrieval items under answer-preserving shuffles for the knapsack, s0le and the 16-bit model at the two target budgets. If the knapsack's wins come from being more stable, it should be more stable than s0le on the same items even when we compare only items both got wrong, or only items both got right. This runs only if E-0012 does not already falsify the stability hypothesis.

- Type: discriminative
- Target claims: C-0053 (C-0042's mechanism link on verdict items; C-0041 is reported on the same items)
- Depends on: E-0012
- Gate: if E-0012's locked rule falsifies C-0042, this experiment is cancelled unrun (B's condition: a failed ranking test makes this mechanism check moot).
- Question: Within the same items and the same original-correctness stratum, is the knapsack more shuffle-stable than s0le at 5.155 and 5.762 GiB?

## Machine-readable predictions
```predictions
- claim: C-0053
  metric: delta_agree_both_wrong_5762
  group: knapsack_minus_s0le_5762
  direction: above
  threshold: 0.0
  why: "At 5.762 GiB, higher knapsack agreement on items both arms got wrong means its stability is not a by-product of being correct."
- claim: C-0053
  metric: delta_agree_both_wrong_5155
  group: knapsack_minus_s0le_5155
  direction: above
  threshold: 0.0
  why: "At 5.155 GiB, higher knapsack agreement on items both arms got wrong means its stability is not a by-product of being correct."
- claim: C-0053
  metric: delta_agree_both_correct_5762
  group: knapsack_minus_s0le_5762
  direction: above
  threshold: 0.0
  why: "At 5.762 GiB, higher knapsack agreement on items both arms got right means greater stability at equal original correctness."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0053 (intrinsic stability) | Δagree > 0 (interval above 0) in both the both-wrong and both-correct strata at both targets | Δagree interval at or below 0 in some stratum at either target |
| C-0041 (compression corrects FP16 errors) | Knapsack-only wins are enriched for FP16-wrong items | No enrichment; reported, not decided here |

## Design
- **Manipulated variable:** answer-preserving shuffle of demonstration order (ICL) or document order (RAG). 6 shuffles per item, plus the original order.
- **Items, per task and per target budget,** from the archived HELMET-200 ICL and KILT RAG outputs:
  - all knapsack-only-correct and all s0le-only-correct items (the two discordant groups);
  - all both-wrong items, capped at 60 per task by a seeded uniform draw (seed 0);
  - a seeded uniform draw (seed 1) of both-correct items, equal in number to that task's discordant count.
- **Arms:** knapsack (unchanged comparator), s0le, FP16. The configurations come from the existing archs.csv files.
- **Primary estimand:** paired knapsack-minus-s0le agreement on identical items within the both-wrong stratum and, separately, within the both-correct stratum. The agreement statistic and the invalid-output convention are the same as in the E-0012 analysis.
- **The two discordant groups are reported separately and descriptively.** Within them, original correctness differs by construction, so they cannot show intrinsic stability.
- **Reported on the same items:** FP16 correctness on the original order, so FP16-error correction (C-0041) and instability are both visible. Also generated tokens and the first-divergent-token logit gap.
- **Hardware:** A100-80GB, to match the stored outputs (charter: same GPU type within a comparison).
- **Known-answer test:** each arm's original-order answer must reproduce the archived answer on at least 98% of items before any shuffle is read. Otherwise the outcome is I (inconclusive). A one-item smoke test runs first.

## Metrics
- **Primary:** Δagree in the both-wrong stratum and in the both-correct stratum, at 5.155 and 5.762 GiB. Intervals from a 2000-resample item bootstrap.
- **Secondary:**
  - SC, SW, D and INV decomposition per stratum;
  - per-task tables;
  - FP16-wrong share among each discordant group;
  - tokens and logit gaps.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Both strata Δagree > 0 (interval above 0) at both targets | The archived winner is more stable at equal correctness | C-0053 proposed supported (needs audit) | S8, then S3 if C-0052 is also positive |
| Some stratum at either target has an interval at or below 0 | Stability does not track the wins on verdict items | C-0053 proposed refuted | S8 |
| Intervals cross 0 in a stratum without excluding it, or a stratum has fewer than 15 items | Imprecise | Unchanged | S8 |
| Reproduction below 98% | Pipeline mismatch | Unchanged, outcome I | Fix and resubmit as a new experiment |

## Budget
- Max GPU-hours: 30 (estimate about 14, from B's figure of roughly 200 items × 6 shuffles × 3 arms × 2 budgets; per-pass time unmeasured; projected after the smoke test, stop if above 30).
- Max wall-clock: 48 h including queueing.

## Pseudocode
```
assert E0012 decision != falsified
for b in [5.155, 5.762]:
  items = discordant(b) ∪ sample(both_wrong(b), cap=60, seed=0) ∪ sample(both_correct(b), n=len(discordant), seed=1)
  for arm in [knapsack, s0le, fp16]: outs[arm,b] = run(items, shuffles=6+original, A100)
  assert reproduce_rate(original order) >= 0.98
  for stratum in [both_wrong, both_correct]: Δ = item_bootstrap(agree(knap) - agree(s0le) on stratum)
  describe(discordant groups separately); fp16_correctness_table(); tokens; logit_gap()
```
~~~

~~~prereg
# Preregistration — Shuffle agreement versus verdict across a uniform configuration pool

**In plain words:** The knapsack-versus-s0le comparison is one pair. This tests whether shuffle agreement ranks many uniformly sampled configurations the way the fresh benchmark does, and whether it does so better than the project's existing score J. Only a positive result here would make shuffle agreement a candidate search metric.

- Type: discriminative
- Target claims: C-0052 (generalization; disposition separate from C-0042's four-budget pair test)
- Depends on: E-0012, E-0013
  - E-0012 supplies the probe protocol, the knapsack and s0le agreement values, and the decision gate.
  - E-0013 (T07's uniform sample of memory-feasible configurations) supplies the configurations and their fresh six-task verdict scores.
- Gate: cancelled unrun if E-0012's locked rule falsifies C-0042 (B's condition).
- Question: Does agreement rank-correlate positively with fresh verdict score across the pool at 5.155 and 5.762 GiB, and more strongly than negative J?

## Machine-readable predictions
```predictions
- claim: C-0052
  metric: mean_spearman_agree_verdict
  group: pool_mean_over_5155_5762
  direction: above
  threshold: 0.0
  why: "A positive mean rank correlation between agreement and fresh six-task score means agreement ranks configurations the way the benchmark does."
- claim: C-0052
  metric: mean_spearman_agree_minus_negJ
  group: pool_mean_over_5155_5762
  direction: above
  threshold: 0.0
  why: "A positive excess over the negative-J correlation means agreement ranks the pool better than the existing FP16-divergence score."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0052 (agreement generalizes) | Mean ρ_agree lower bound > 0, both within-budget ρ_agree > 0, mean(ρ_agree − ρ_−J) lower bound > 0 | Upper bound of either at or below 0 |
| H-fid (agreement is only fidelity) | ρ_agree ≈ ρ_−J | — |
| H-ceil (insensitive) | Saturated agreement, so ρ is undefined or about 0 | — |

## Design
- **Configurations:** E-0013's uniform pool at 5.155 and 5.762 GiB. If more than 15 per budget, draw 15 uniformly with seed 0, so that the run fits the 64 GPU-h cap.
- **Probe:** E-0012's generators, parser and shuffle scheme, read from its locked prereg, with fresh item seeds and half its items per generator. The knapsack and s0le are not part of the pool and are not ranked.
- **Verdict score:** each configuration's equal-weighted six-task mean on E-0013's frozen fresh panel. Verdict data only judge the metric; nothing is fitted to them.
- **J:** read from E-0013 or the archive if recorded. Otherwise compute it with the existing J script. J is a comparator only and is not proposed as a metric.
- **Statistics:**
  - Within each budget b: ρ_A,b = Spearman(agreement, verdict) and ρ_J,b = Spearman(−J, verdict). Negative J is used because lower J is better.
  - Combined: mean over the two budgets with equal weight.
  - Bootstrap 2000 resamples jointly over configurations (within budget) and synthetic items; 95% percentile intervals.
- **Saturation rule:** if any budget has fewer than 3 distinct agreement values, or every configuration is above 0.98, the correlation is undefined and the outcome is S (saturated).
- **Known-answer tests:**
  - A planted score equal to the verdict must give ρ = 1.
  - A planted score equal to negative verdict must give ρ = −1 and fail the test.
  - A one-configuration smoke test with timing comes first. If projected cost exceeds 60 GPU-h, items per generator are reduced (shuffles are not), and the reduction is locked before any verdict is read.
- **Seeds:** item seeds disjoint from E-0012's; bootstrap seed 0.
- **Power caveat:** with 15 configurations per budget, only correlations around 0.5 or larger are resolvable. A null result bounds the effect and is not a proof of none.

## Metrics
- **Primary:** mean ρ_agree, and mean (ρ_agree − ρ_−J).
- **Secondary:**
  - within-budget correlations;
  - per-task correlations;
  - the SC, SW, D and INV decomposition per configuration;
  - correlation of agreement with negative J.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Mean ρ_agree lower bound > 0, both within-budget ρ_agree > 0, excess over ρ_−J lower bound > 0 | Agreement ranks the pool, beyond J | C-0052 proposed supported (needs audit) | S3: derive the metric, then a prospective locked-pick trial |
| Mean ρ_agree upper bound ≤ 0, or excess upper bound ≤ 0 | It does not rank, or adds nothing over J | C-0052 proposed refuted | S8; graveyard candidate |
| S (saturated) | The probe cannot separate configurations | C-0052 proposed refuted as uninformative | S8 |
| Otherwise | Imprecise | Unchanged | S8 |

## Budget
- Max GPU-hours: 64 (estimate: about 1.9 GPU-h per configuration at 960 passes × 7 s, unmeasured, × 30 configurations ≈ 56, plus J if needed).
- Max wall-clock: 72 h including queueing.

## Pseudocode
```
assert E0012 decision != falsified and E0013 verdict exists
pool = {b: sample(E0013.configs[b], 15, seed=0) for b in [5.155, 5.762]}
smoke_time(pool[5.155][0]); lock_item_count_if_needed()
for b, c in pool: agree[c] = probe(c, E0012.protocol, fresh_seeds, half_items); J[c] = lookup_or_compute(c)
if saturated(agree): outcome S
ρA_b = spearman(agree, verdict); ρJ_b = spearman(-J, verdict)
boot over configs×items → CI(mean ρA), CI(mean ρA - mean ρJ); apply table
```
~~~

~~~brief
**What changed.** The shuffle-stability hypothesis now has three rival explanations to rule out (fidelity to the 16-bit model, repeated wrong answers, document position), plus a plan to test them mostly from the running experiment's outputs.
**Question.** Does a compressed configuration's answer agreement across order shuffles (C-0042) predict the benchmark ranking, and why?
**Result.** No new GPU probe for now. First, read the locked protocol and output schema of E-0012 (the running experiment on C-0042). Then split its agreement into correct-answer repeats, wrong-answer repeats, different answers and invalid outputs. Also adjust for matching the 16-bit model and check gold-document position. Proposed follow-ups, run only if E-0012 does not falsify C-0042: a rerun of archived verdict items, compared within correctness strata (about 14 GPU-hours), and a rank test over a uniform configuration pool against J (up to 64 GPU-hours).
**Why we think so.** Reasoning only. One cited paper (Lu et al.) shows that demonstration order changes few-shot accuracy, without compression.
**What would prove it wrong.** C-0042 fails if knapsack-versus-s0le agreement is ordered opposite to the archived verdict at two or more of the four budgets, or if every arm's agreement exceeds 0.98. A gap that vanishes after adjusting for 16-bit matching would bear only on why agreement differs, not on that ranking decision.
**Disagreements.** One model wanted a new four-budget probe now; the other said E-0012 already covers it. Reading E-0012's protocol settles it at no GPU cost.
**Next.** CPU analysis after E-0012 finishes (0 GPU-hours).
~~~