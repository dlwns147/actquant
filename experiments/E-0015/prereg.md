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
