# Review of vsp1

**Proof: valid.** I found no step that fails and no counterexample that satisfies A1–A7.

**Forecast: not ready.** The first error that changes this verdict is in `forecast_vs_rival` and step 12. The author says the records give no numerical bound on ε, but they give a usable estimate (point 1 below).

## 1. Steps

| Step | Check | Result |
|---|---|---|
| 1 | The telescoping uses only A1 and V_{T+1}=R. Marginalising a hidden sampler or batch state into the conditional kernel is legitimate, and no absolute continuity is needed. | holds |
| 2 | Induction over storage events, with each plan's own later residuals | holds |
| 3 | Integral remainder, factor 1/6, and \|ΣΔp·Q\| ≤ TV | holds |
| 4 | Uncentred second moment; block cross term r_iᵀK_ij r_j (the ½ cancels by symmetry) | holds |
| 5 | Φ′ and Φ″; the squared label gradient is 1/4 for both labels at p=1/2 | holds |
| 6 | The four-head loss gives 2 ≠ 0 | holds |
| 7 | E zzᵀ=λP, and Pr(x_i=1, x_j=0)=λ, so (7) follows | holds |
| 8 | Sign of (8) | holds |
| 9 | Unbiasedness, (10), and N = 5,000 / 160,000 | holds |
| 10–11 | (11), (12), and the two-scorer non-identifiability argument | holds |
| 12 | Arithmetic is correct, but the reading of the records is incomplete | see point 1 |

## 2. Points that change scope or the decision

**Point 1: ε can be estimated from the supplied facts.**
- The author declines to use the cap rate as F because the cap scoring rule is "unconfirmed". `CHARTER.md` §3b states it for Suite v1: `finalize87 (boxed answer, capped = 0)`. What remains is to confirm that the p39 harness (run131) uses the same rule.
- If it does, w = 100 − accuracy − cap rate is nearly constant in p39:

| Set | Accuracy % | Cap % | w % |
|---|---|---|---|
| DG82, seeds 6–9 | 78.54 | 17.5 | 3.96 |
| DW82, seeds 6–9 | 74.38 | 22.1 | 3.52 |
| D82, seeds 6–9 | 73.33 | 22.9 | 3.77 |
| DW82, seeds 0–1 | 70.83 | 25.4 | 3.75 |
| DG82 rerun, seeds 4–5 | 79.17 | 17.1 | 3.75 |
| DG82 original, seeds 4–5 | 77.08 | 18.3 | 4.58 |

- On seeds 6–9, d alone gives these predictions:

| Pair | Predicted from d | Measured |
|---|---|---|
| DG82 − DW82 | +4.6 | +4.17 |
| DG82 − D82 | +5.4 | +5.21 |
| D82 − DW82 | −0.8 | −1.04 |

- This is the retrodiction that task point 5 asked for. The author instead offers an interval of −100 to +100 points.
- It remains an accounting result. It does not show why DG82 caps less often.
- The paired SE of the w difference is not recorded. An independent-row binomial estimate is about 1.2 points, so ε near 0 is not established.

**Point 2: the label-free check is not a cheap pre-check.**
- F is known only after a full rollout to the cap. On synthetic items with known answers, scoring costs almost nothing.
- So d̂ needs essentially the same rollouts as Δ̂. Condition (12) avoids the labels but not the accuracy run.
- Task point 3 is therefore met only in form. Nothing in the derivation predicts f from quantities available before generation.

**Point 3: the author's own variance formula argues against the proposed price, and this conclusion is not drawn.**
- p39 ran 1,920 rows in about 3 GPU-h, or about 640 rollouts per GPU-h. The 64 GPU-h limit then buys about 41,000 rollouts.
- By (10), the SE bound at r=32 is √(64/41,000) ≈ 4.0 points. The 80%-power detectable effect is about 11 points, against the observed gap of about 5.
- For one exchange the SE bound is about 0.7 points. A 5-point gap spread evenly over 32 exchanges is about 0.16 points each. A DP on these prices would mostly select noise.
- This assumes a fresh plan per rollout. One plan per job adds the job variance seen in p39 (τ = 3.62 points).
- For this unregularised estimator at the 64 GPU-h limit, the result supports task answer (b). It does not support "open".

**Point 4: Theorem 2 does not cover the DP decision.**
- β is optimal on average over uniform random plans in Ω_k with two widths. A DP picks an extreme plan, where η is neither bounded nor sampled.
- The model menu is {3,4,6,8}, while 9 of the 24 E-0152 swaps around the Eq. 8 plan are 2↔3. Heads at 2 bits stay fixed, so this price cannot replace Eq. 8 over its full menu.

**Point 5: Theorem 1 gives no usable number here.**
- E-0147 p3 measured a mean per-step TV near 0.05 from one exchange's K3 payload change alone. Over about 8,000 tokens the summed bound is in the hundreds, while |Δ| ≤ 1.
- The expansion explains what Eq. 8 omits. It cannot certify an order.

**Point 6: the strongest rival is not separated.**
- The extended rival J = a − bG − cf contains rule (12) with ε=0 as the case b=0, c=1. The "+6 to +10 points" example therefore separates the model only from plain Eq. 8.
- The other predictions are an identity (7), a sampling formula (10), and a vacuous interval. None could favour this model over the extended rival.

## 3. Value

- **Known ingredients:** the performance-difference identity (Cheng & Boots, Lemma 1), the randomised-assignment marginal effect (Hainmueller et al., §3), and the continuation-value idea with paired full rollouts (`consult_1218-2015.md`). The author concedes most of this.
- **What is added for this decision:** the fixed-byte exchange price, its variance growth with r, and the proof that scorer-blind observations cannot identify the sign. These are enough for `valid` rather than `known`, but the useful content is mainly negative.

```proof_review
verdict: "valid"
points: [{at: "step 12 | feasibility forecast_vs_rival", issue: "Claims the records give no numerical ε. CHARTER §3b states capped = 0 for the Suite v1 scorer; if run131 uses it, p39 gives w = 3.96 / 3.52 / 3.77 % for DG82 / DW82 / D82, and d predicts all three seed 6-9 accuracy gaps within 0.5 points.", fix: "Confirm the run131 cap rule, set F = cap hit plus extraction failure, report w differences with paired item-cluster SE, and replace the -100..+100 interval with this retrodiction, labelled as accounting and not as a cause."}, {at: "step 11 | consequence", issue: "F is observed only after full generation to the cap, so d costs essentially the same rollouts as the accuracy difference. It is label-free but not a check available before an accuracy run.", fix: "Give a predictor of f from pre-generation inputs, or state that no cheap pre-check was found."}, {at: "step 9 | consequence", issue: "With p39 throughput (about 640 rollouts per GPU-h), 64 GPU-h gives an SE bound near 4.0 points at r=32 and 0.7 points per single exchange, against a 5-point plan gap. The price cannot guide a DP at that budget, yet the decision is left open.", fix: "State answer (b) for this unregularised estimator at 64 GPU-h, or derive a lower-variance estimator and its bias."}, {at: "statement 2 | A6", issue: "β is the best additive price on average over two-width random plans. The DP optimum is an extreme plan with no bound on η, and heads at 2 bits are outside the menu.", fix: "Limit the claim to average exchanges in Ω_k, or measure η on DP-selected plans and extend the design to the full menu."}, {at: "statement 1 | step 3", issue: "Per-step TV near 0.05 over thousands of tokens makes the summed bound far larger than 1, so the expansion certifies no ordering here.", fix: "State that Theorem 1 is explanatory only for this setting."}, {at: "predictions | rival", issue: "Rule (12) with ε=0 is nested in the extended rival J = a - bG - cf, and the remaining predictions are identities, a sampling formula or a vacuous interval.", fix: "Give a pair type where the price and the fitted extended rival predict different signs by more than the combined error."}]
counterexample: "none"
scope: "Theorem 1 is exact for any two plans with the same inputs, cap and scorer, but its Taylor form certifies no order here. Theorem 2 holds for two-width, equal-added-byte exchanges averaged over uniform Ω_k, with other heads fixed (including any at 2 bits), K3 and W4 fixed, and the same job-shape distribution. Theorem 3 is conditional on η or ε; ε looks small on the p39 dev items if capped rows score 0, and is unmeasured elsewhere."
open: [{assumption: "A7 with F including cap hits", decision_it_changes: "whether cap probability can stand in for accuracy as the target", cheapest_check: "read the run131 scorer and count correct capped rows in the stored p39 outputs; no GPU"}, {assumption: "A6 (ε)", decision_it_changes: "whether d orders plans without labels", cheapest_check: "paired item-cluster SE of the w differences from stored p39 rows, then one independent synthetic set"}, {assumption: "G(A) > G(B) for an observed pair", decision_it_changes: "whether Eq. 8 has any accuracy misordering to fix", cheapest_check: "compute Eq. 8 totals for DG82, DW82 and D82 from the existing cost table; no new rollouts"}, {assumption: "A6 (η) at DP-selected plans", decision_it_changes: "whether an additive price may enter the DP", cheapest_check: "only if the estimator becomes affordable: paired rollouts of a few DP-selected plans against their price prediction"}, {assumption: "A5", decision_it_changes: "the real SE and GPU cost of the price", cheapest_check: "between-job variance from stored p39 rows, and whether the engine can run a different plan per row"}, {assumption: "A4", decision_it_changes: "use of the closed form (1) instead of the general Γ", cheapest_check: "packed byte table for 3/4/6/8 bits per head"}, {assumption: "A2-A3", decision_it_changes: "none at present, because the decision does not use the Taylor form", cheapest_check: "defer"}]
design: "unsupported: the direct paired comparison is sound but repeats the consult's step; adopting the price in a DP does not follow, because η at the DP optimum is unbounded and the variance formula puts wide-plan contrasts out of reach at 64 GPU-h"
predictive: "not ready: missing a derived (not illustrative) d and ε with uncertainty, the p39 cap-rate retrodiction, Eq. 8 totals for the observed plans, fitted coefficients for the extended rival, and a held-out plan pair where that rival and the price disagree"
```
