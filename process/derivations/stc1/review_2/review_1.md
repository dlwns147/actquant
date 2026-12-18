**Verdict: valid.** The growth bound (Prop. 1), the error-reduction bound (Prop. 2) and the byte exchange all follow from their assumptions. They do not support the plan change. The guarantee is weaker than deleting the head, and Eq. 8 gives the control no credit, so the new plan comes only from the rule that excludes 4 bit.

## 1. Steps

| Step | Result |
|---|---|
| 1–4 | Correct. Left action commutes with column selection, the selected-column norm bounds ‖S_t‖ from below, and the acceptance test plus zero branch gives ‖X_t‖ ≤ κL_t. t = 0 and S_t = 0 are covered. |
| 5 | Eq. (10) is correct. The sum bound on δ_t needs ‖A_t‖ ≤ 1, which the step states as a condition. |
| 6 | Correct: (R_raw − 1) − (κ + 1). |
| 7 | f_t ≥ κ⁻² and the projection inequality are correct. |
| 8 | Correct. The bound does not use the propagated sum. |
| 9 | Correct: 2,048 bytes = 4 FP32 columns. 4.44944 and 1/768 recompute. |
| 10 | The DP induction is correct for any given costs and feasible sets. See section 4 for what those costs miss. |
| 11 | The equal-byte candidates exist. The width it calls unknown is in the folder (section 4). |
| 12 | Recomputes: rates 0.001479 and 0.002673, interval [24.6, 50.8]. |
| 13–14 | The arithmetic and the non-identification argument are correct. The 10% recovery is labelled as judgment. |

## 2. Counterexample

I found none to the statement. It holds for any codec, because acceptance enforces it.

Two cases show what it does not give:
- **Deleting the head:** X_t = 0 gives R = 0 and e = 1 at no code or reference-column cost. The theorem guarantees only e ≤ 9 at κ = 8. On guarantees alone, deletion beats the 8,192-byte control.
- **Harm to a healthy state:** if S_t has no energy in the columns I, then L_t = 0. An uncontrolled path with e = 0 is then erased to e = 1. The derivation admits the erasure, and no fact in the folder bounds f_t.

## 3. Assumptions

- **A1:** plausible from the GDN form. Comparing raw and controlled paths on the same inputs (Prop. 2) is safe for forced replay, not for free generation.
- **A2:** plausible but unmeasured. `frontier.md` notes that ‖A‖ ≤ 1 fails for GDN-2 erase, so the δ_t sum would not transfer there.
- **A3:** implementable, but untested for queue cancellation and for the write after a zero state.
- **A4:** E-0146 and E-0147 support equal overhead for 2↔4 and 2↔3 bit. The new column array is unmeasured.
- **A5:** not used by the theorem. It rests on one head and one window.
- **A6:** carries the whole accuracy case and has no direct evidence.

## 4. Consequences

**The rival's width is known.** `earlier/csx1_derivation.md:683` records that screened A puts all four heads at 4 bit. The only relevant exchange is therefore (4,0) → (3,4).

**Eq. (16) does not see the benefit.**
- It scores write-back differences at the reference input, so accumulated growth never enters.
- Whenever the control does not trigger there, C(3,4) = C(3,0).
- The bytes equal those of (4,0). If cost falls with width, as is usual, (4,0) is at least as good and the DP never picks (3,4).
- The plan changes only because F_h excludes 4 bit for lack of a proof.
- That rule is applied to (22,16) alone. The other three screened heads keep 4 bit with no proof.

**The first check is too short.** Replaying 4 bit on the E-0148 input covers 4,095 writes, but the claim runs to 16,384. R = 10 was crossed at 1,557 (2 bit) and 3,487 (3 bit). Extending those two points linearly or geometrically puts a 4-bit crossing near 5,400 or 7,800. This is my rough extrapolation, not a derived result, but it means a clean 4K replay would not settle the question.

**Accuracy recovery is not predicted.** The +2.99 pt is a judgment, and it is measured against QQ, whose plan has this head at 2 bit, not against screened A.

## 5. Value

The reference-column certificate is not in the supplied earlier derivations or literature notes, so I do not call it `known`. The gain is modest: the bound is enforced by construction and says nothing about the memory that is kept. arXiv:2610.15139 already shows that taking the scale from the FP state removes the inflation but recovers only part of the loss (excess NLL 5.39 → 3.57).

## 6–7. Open assumptions and readiness

The ranking is in the block. The derivation is not ready as a predictor:
- The 33.1 endpoint falls inside the interval, but that tests A5, not the control. The value was already public, and the interval spans a factor of two.
- The R ≤ 8 prediction can only expose an implementation or assumption failure.
- The rival has no number for the same quantity.

```proof_review
verdict: "valid"
points: [{at: "consequence (steps 10-11, Eq. 16-17)", issue: "Eq. 16 scores write-back differences at the reference input, so accumulated growth never enters. When the control does not trigger there, C(3,4)=C(3,0), at the same bytes as (4,0). If cost falls with width, the DP never picks (3,4). The plan changes only because F_h excludes unproved 4 bit, and that rule is applied to (22,16) but not to the other three screened heads", fix: "Show 4 bit violates the growth limit within T, or add a derived cost of accumulated growth in Eq. 8 units. Apply one feasibility rule to all four heads and report C(3,4)-C(4,0)"}, {at: "statement / A6", issue: "The guarantee e<=kappa+1=9 is weaker than deleting the head, which gives R=0 and e=1 with no code or reference-column bytes. The theorem therefore cannot justify spending 8,192 bytes on 3-bit codes plus 4 columns", fix: "Add a zero-width (deleted head) candidate as a baseline and prove or measure a retained-signal bound: e_t<1 or readout error below the zero state and below (4,0)"}, {at: "step 11", issue: "The width of (22,16) in screened A is treated as unknown, but earlier/csx1_derivation.md:683 records all four screened heads at 4 bit", fix: "Fix the comparison to (4,0)->(3,4) and drop the 6- and 8-bit branches"}, {at: "consequence (section 7.2, check 1)", issue: "The E-0148 input has 4,095 writes while the claim covers 16,384. R=10 was crossed at 1,557 (2 bit) and 3,487 (3 bit), so a 4-bit crossing after 4K is plausible and a clean 4K replay would not settle it", fix: "Replay 4 bit to 16,384 tokens, logging R_t at every write"}, {at: "step 7", issue: "No fact bounds f_t. If f_t<1/64 at kappa=8, the reference itself lies outside the allowed radius and a healthy state can be shrunk or erased", fix: "Compute min f_t over prefixes for the fixed columns on captured inputs and on a separate window before keeping the candidate"}]
counterexample: "None to the statement. Against usefulness: X_t=0 satisfies the theorem with e=1, better than the guaranteed 9. If S_t has zero energy in columns I, then L_t=0 and an uncontrolled path with e=0 is erased to e=1"
scope: "Growth bound: any head with left-acting GDN updates, along the inputs of the controlled run, T<=16384, given a verified delta_t and a checked packed norm; otherwise only Eq. 10. Error reduction: raw and controlled paths sharing the same inputs (forced replay), not free generation. Byte exchange: equal fixed overhead, supported by records for 2, 3 and 4 bit, with the new column array unmeasured. No claim on retained memory, readout, accuracy, or gain over screened A"
open: [{assumption: "Implicit: 4 bit on (22,16), the width screened A uses, is unstable within 16,384 writes", decision_it_changes: "Whether any control is needed. If 4 bit is stable, (4,0) stays and stc1 is parked", cheapest_check: "Measurement: the E-0148 solo replay with this head at 4 bit, extended to 16,384 tokens, logging R_t at every write"}, {assumption: "A6, retained signal: the controlled 3-bit state beats both the zero state and (4,0)", decision_it_changes: "Whether (3,4) is worth its bytes or the head should be deleted or kept at 4 bit", cheapest_check: "On the captured E-0148 inputs, compare e_t and readout error for (3,4), (4,0) and the zero state, before any generation run"}, {assumption: "A6, column energy: f_t>=1/64 on every prefix for fixed columns", decision_it_changes: "Whether r=4, kappa=8 is admissible or erases healthy state", cheapest_check: "Data in hand if the E-0148 captured inputs and S_0 were kept: recurse S_t in float64 and compute min f_t. No model run"}, {assumption: "A3", decision_it_changes: "Whether the bound holds for the packed codec", cheapest_check: "Unit test of the write with cancelling past state and queue, scale underflow, and the write after a zero state"}, {assumption: "A2", decision_it_changes: "Whether R<=8 or only the relaxed Eq. 10 can be claimed", cheapest_check: "Argument: a rounding bound on the FP32 column recursion, checked against float64 on the captured inputs"}, {assumption: "A4", decision_it_changes: "Whether (4,0)->(3,4) is an equal-byte exchange in measured memory", cheapest_check: "Count the bytes of the packed layout with the column array and alignment"}, {assumption: "A5", decision_it_changes: "None in the plan; only the growth-rate prediction", cheapest_check: "Endpoint on an independent non-benchmark window, predicted before the run"}]
predictive: "not ready: the one held-out number (33.1 in [24.6,50.8]) tests A5, not the control, and is retrospective on one window with a twofold interval. R<=8 is enforced by construction. The +2.99 pt is judgment and is relative to QQ, not screened A. Missing: a derived 4-bit R_t or crossing time up to 16,384, a derived retained-signal or readout error for (3,4) versus (4,0) and the zero state, f_t values, and the rival's number on the same quantity"
```
