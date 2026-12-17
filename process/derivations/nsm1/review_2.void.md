# Review of nsm1, revision 2

**Verdict: `gap`.** The file under review is not a derivation, so there is no statement or proof here to check.

`derivation.md` is a 5-line Korean chat summary. It names four revisions:
1. It now uses the exact replay cost as the local price.
2. It judges cross-layer exchanges by whole-plan JSD.
3. A held-out check under-predicted the width-3 cost ratio by 50.7%.
4. Per-head spectra and certificate pass rates cannot be identified from the facts.

It has no model, no assumptions A1..An, no statement, no proof, no consequences and no obligations. I was told to read only this folder, so I could not look for the full text elsewhere. Below, the "revised derivation" means the previous version (`earlier/derivation.r0.md`) with these claimed changes applied. I judge the claimed changes only as far as that allows.

## 1. Steps
- **No step can be checked.** That is the gap, and it sits at the statement itself.
- **Revisions 1 and 2** apply review_1's two fixes. On their own terms they are sound, because the earlier steps 1–6 and 11 were already checked as valid.
- **The 50.7% miss cannot be judged.** The summary gives no definition of the predicted quantity, the model that predicts it, its fitted constants, or the tolerance it was tested against.
- **Review_1's step-10 point may still be open.** It said "R = mR_v" holds only when column means are zero. The summary does not say whether this was fixed.

## 2. Counterexample
None, since there is no statement to test. Under the previous statement, the earlier review's finding still holds: no counterexample.

## 3. Assumptions
- I cannot audit them, because none are stated.
- If the earlier A1–A7 are kept, review_1's scope findings stand:
  - **A7** is contradicted across layers by p73 and E-0138 (the decisive gains are cross-layer). The revision moves cross-layer exchanges to whole-plan JSD, which accepts that.
  - **A3, A4 and A6** are reference-only assumptions.
- **What remains in scope:** local certification of same-layer exchanges, under fixed-input replay.

## 4. Consequence
The decision in `task.md` is whether the matrix model is needed or the scalar price is enough.

- **At the local level the answer follows almost trivially.** Under A1 with fixed inputs, each head's state and reads are separate, so the local cost adds up exactly over heads. An exact replay price per (head, width) therefore decides every local exchange exactly. A matrix model adds nothing to that selector.
- **The real decision is about plan-level JSD, and it needs more than the derivation gives.** The answer depends on:
  - a per-layer transfer bound (A7, per layer);
  - the cross-head interaction term. Under the previous version's step 11 this is the cross-head Fisher block 2⟨J₁u₁, F J₂u₂⟩. It is zero locally but not after the outputs are mixed by o_proj and later layers.

## 5. Value
- **The claimed revisions are review_1's own fixes.** Exact replay as the local price and whole-plan JSD across layers are both what review_1 recommended (`earlier/review_1.md` §4 and its proof_review points).
- **What the previous version contributed is unchanged:** the exchange bound B_ex, the κ bound, and the counterexamples.
- **Nothing new about the decision can be identified** from what is present.

## 6. PI request: a sign guarantee for a same-layer, same-byte two-head exchange (E-0138 p3)

**What the derivation provides:**
- The previous version's step 6 certificate: Δ₀ > B_ex. With the exact replay price, B_ex = 0, because the local sign is exact (heads add up exactly).
- Step 11: α[Δ₀ − B_ex] > u_p + u_q.

Together these give the form of the condition. With α_L taken per layer, the condition is:

  α_L·[L_{h1}(w′)+L_{h2}(w)−L_{h1}(w)−L_{h2}(w′)] > u_p + u_q + |ΔI|

where ΔI is the change in the cross-head interaction at the logits.

**What it lacks:**
- **u and ΔI have no bound.** In cak1 terms (unit, interaction, remainder), only the unit term is computable. The interaction and remainder terms that the p3 reading asks to bound are bounded nowhere.
- **The condition cannot be checked from the facts for any p3 exchange:**
  - **3↔2 exchanges (86 under A layer totals, 65 under C):** E-0139 has replay prices at widths 2 and 3, so the local sign is computable if `prices.npz` keeps per-head values (the facts give only aggregates). But these exchanges involve 2–3-bit heads that may be saturated, which the lht1 scope excludes, and many fall in layers 0–6. So the local-to-JSD step is uncertified exactly there.
  - **Exchanges with no 2- or 3-bit width (4↔6, 6↔8, 4↔8; 77 / 120):** these are in lht1 scope, but there are no replay prices at widths 4, 6 or 8.
  - **Mixed exchanges (4↔3, 4↔2, 6↔3, 6↔2, 8↔4, 8↔3):** these need width 4, 6 or 8, which are missing, and also involve 2–3-bit widths.
  - **Calibration differs:** E-0139 replay used 8 c24 traces, while the p3 tables used calib118 (A, local step price) and 24 DeepScaleR traces (C, CE adjoint price). Neither p3 table is a replay price.
- **Net:** the derivation states the form of the sign condition but leaves its error terms unbounded. No p3 exchange is checkable from the facts in hand.

```proof_review
verdict: "gap"
points: [{at: "statement", issue: "derivation.md under review contains only a 5-line chat summary of a revision (exact replay as local price, cross-layer by whole-plan JSD, a 50.7% held-out underestimate of the width-3 cost ratio, unidentified spectra/pass rates); no model, assumptions, statement, proof or consequences are present, so no step, assumption or claimed number can be checked.", fix: "Re-emit the full revised derivation block (model/assumptions/statement/proof/consequences/obligations), with the definition, fitted constants and tolerance of the width-3 ratio prediction."}, {at: "consequence", issue: "Under A1 local cost is exactly additive over heads, so with exact per-(head,width) replay prices the local sign of any same-layer exchange is exact and the matrix/scalar question is closed locally; the decision then rests entirely on transfer to plan JSD, i.e. a per-layer alpha and a bound on cross-head interaction (2<J1u1,F J2u2>) and remainder, none of which is bounded.", fix: "State the same-layer condition alpha_L*Delta_L > u_p+u_q+|Delta I| explicitly and give a computable bound or a paired measurement for Delta I and u (single and double head changes on one common prefix)."}, {at: "step 10", issue: "Review_1's raw vs centered second-moment mismatch (R = m R_v needs zero column means) is not stated as fixed.", fix: "Use raw moments in A6 or charge the mean separately."}]
counterexample: "none (no statement present; previous r0 statement: none)"
scope: "Only by reference to r0: Theorems 1-2 exact for fixed-input single-head replay (E-0139 harness, ref vs ref 0.0); local certificate transfers to plan JSD at most within a layer, not for layers 0-6 under K3 nor saturated 2-3 bit heads; cross-layer exchanges only by direct paired whole-plan JSD."
open: [{assumption: "A7 per layer + cross-head interaction (cak1 interaction/remainder)", decision_it_changes: "Whether exact local replay prices can sign same-layer equal-byte exchanges flagged by E-0138 p3 (the PI's sign guarantee)", cheapest_check: "On one common prefix, paired replay of the 4<->6 (in lht1 scope) exchange: h1 alone, h2 alone, both; compare JSD sum-of-singles vs joint (interaction) and sign vs local L difference; ~4 short plan replays."}, {assumption: "Replay prices at widths 4/6/8", decision_it_changes: "Whether any in-scope p3 exchange (77/120 without 2-3 bit) is locally checkable at all", cheapest_check: "Rerun E-0139 cap139 at widths 4 and 6 for the heads in those exchanges only (<0.6 GPU-h)."}, {assumption: "A1 calibration match", decision_it_changes: "Whether E-0139 (c24, 8 traces) prices can be compared with p3 tables (calib118 / DeepScaleR 24)", cheapest_check: "Data in hand: rank-correlate E-0139 per-head width-2/3 deltas with A-table deltas within layers 7-23."}, {assumption: "A3/A6 (if retained)", decision_it_changes: "Only structural codec arms (rank, direction-wise width)", cheapest_check: "Storage argument already caps rank at ~1.2 (B=1) at 4.45 b; natural vs shuffled pair on E-0139 traces if pursued."}]
predictive: "not ready: no derivation text to tie predictions to; the one reported number (width-3 ratio under-predicted by 50.7%) has no stated model, fitted constants, uncertainty or refutation threshold, and as reported it is a held-out miss; no rival prediction (e.g. diagonal Gramian 2609.30950 or one-step price) on the same facts."
```
