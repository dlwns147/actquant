**Verdict: gap.** Theorems 2–4 and all the arithmetic hold. The non-identification claim (the end of Theorem 1, used in step 8 and prediction 5) does not follow once A2 is applied. Closing the gap would not by itself change the plan, so PARK stands.

## 1. Steps

**Step 1 (first failure).**
- The construction is correct: freely fitted injections j_t^obs reproduce any observed trajectory.
- The next claim is that only an independent evaluation at the reference carry breaks this equivalence, and that two-carry data is the minimum information. That does not follow.
- Step 5 defines ξ_t = ν_t(P_{t−1}) + e_b(Z_t⁰). Under A1–A2, Q_b is an explicit map, and P_t follows from S_0, A_t and D_t. So ξ_t is fixed by the inputs and the codec, not free.
- The rival in step 1 (free j_t) and the rival in step 5 (the same ξ_t, f = 0) are therefore different models. Step 8 carries the equivalence from the first to the second.

**A bound already breaks the equivalence.** Suppose ‖A_t‖ ≤ 1, as `stb1cause_note.md` uses. Then:

‖E_T^exo‖ ≤ ‖E_0‖ + Σ‖ξ_s‖

- **2 bit:** R = 8,831 after 4,095 writes. With ‖P+U‖ ≈ ‖S‖ and small arithmetic terms, the exogenous account needs an average single-write error on the clean carry of at least about 2.16‖S_T‖. That is a checkable and demanding requirement, not an unidentifiable one.
- **3 bit:** R = 33.1 needs only about 0.008‖S_T‖ per write, so this bound does not settle it.
- "The universal lower bound on ‖D^fb‖ is 0" (prediction 5) is therefore not proved for the actual codec.

**Remaining steps.**

| Step | Result |
|---|---|
| 2 | Correct, with signed H^eff and the ±8 term |
| 3 | M/4 halves r, c⁰ and c exactly. The codes are unchanged, so Q₂(M/4) = Q₂(M)/4 and the norm ratio is 1.1918 |
| 4 | The split of ΔQ and the error-bound test are correct |
| 5–6 | The recursion, induction, adjoint and pass/forbid inequalities are correct |
| 7 | 1.40×10⁵, 1.341×10⁻³, 8.21×10⁻⁴ and 266.5 all recompute |
| 9 | The exchange sign d_j − d_i and the exact-byte DP are correct |

## 2. Counterexample

I found none to Theorems 2–4. This one is against the necessity claim and prediction 5:

- **Setup:** 2 bit, unit weights, empty queue, a = 1, β = 0, v = 0, and S_0 = 9(1+2⁻¹⁴)·J, with J the all-ones matrix.
- **Codec:** r = 3 and c = 1, so O_t = 9J for every t and ξ_t = −9·2⁻¹⁴J.
- **Actual path:** Σg = 0 and R_t ≈ 1.
- **Exogenous path (f = 0):** R_4095 ≈ 0.75.
- **Result:** D_T^fb = −Tξ, with norm about 0.25‖S‖. The inputs and the codec formula identify it, with no second carry recorded.

This does not refute the narrow reading of Theorem 1, where only the aggregates are given and the codec map is ignored.

## 3. Assumptions

- **A1:** plausible for solo replay. The queue update in `stb1_derivation.md` lines 155–175 does not use O. E-0142's 17% batch match excludes the original batch.
- **A2:** supported on the observed L22 h16 path, up to the reported scale mismatches. It is not used in step 1, which causes the gap.
- **A3:** unverified for unseen paths. On the captured path, its main terms can be computed rather than assumed.
- **A4:** fixed input only. It fails in closed loop.

## 4. Consequences

- PARK follows because no cell differs from the E-0146 screen. It does not follow from non-identifiability. Proving feedback on L22 h16 at 2 or 3 bit would forbid widths the screen already excludes.
- Forbidding a width needs only a threshold crossing. The "exogenous path stays safe" condition in step 9 explains the cause but is not needed for the exchange to flip.
- The cells that could change the plan are the four screened heads at 4 bit. If one crosses τ, screened A is itself infeasible under this criterion. None of them has been tested.

## 5. Value

- This is not a pure restatement. The earlier derivations do not have the two-carry difference f_t or its signed propagation.
- The test f = 0 is weak, because ordinary fixed-step rounding also has an input-dependent error. Finding f ≠ 0 therefore does not show scale-state feedback, which is what the task asks about.
- `frontier.md` reports that arXiv:2610.15139 already isolates scale feedback by taking the scale from the FP state. The propagation sum is LoReS Prop. 3.

## 6–7. Open assumptions and readiness

The ranking is in the block. The derivation is not ready as a predictor: its only held-out test failed, and no plan cell separates it from the rival. I could not check the E-0139, E-0144 and E-0146 numbers in step 10, because those records are not in this folder.

```proof_review
verdict: "gap"
points: [{at: "step 1 (last sentence of Theorem 1; used in step 8 and prediction 5)", issue: "The equivalence holds only for freely fitted injections j_t. Under A1-A2 the step-5 injection xi_t = nu_t(P_{t-1}) + e_b(Z_t^0) is determined by S_0, A_t, D_t, the queue and the explicit map Q_b. So 'only an independent reference-carry evaluation breaks it' and 'the identified lower bound on ||D_T^fb|| is 0' do not follow for the real codec. With ||A_t||<=1, ||P+U||~||S|| and small arithmetic terms, the 2-bit R=8831 already requires a mean single-write clean-carry error >= about 2.16||S_T||", fix: "Limit Theorem 1 to aggregates with the codec map ignored, drop the necessity claim and the 0 bound, and add ||D_T^fb|| >= ||X_T|| - ||P_T+U_T|| - ||E_0|| - sum||xi_s|| - n_T. Compute P_t, xi_t and f_t from the captured inputs"}, {at: "consequence", issue: "PARK follows from 0 cells differing from the E-0146 screen, not from non-identifiability. Forbidding a width needs only a threshold crossing; the exogenous-safe inequality in step 9 attributes the cause and is not needed to flip the exchange", fix: "Separate the feasibility rule (R_t > tau at some t) from the attribution rule, and rest PARK on the absence of a differing cell"}, {at: "Theorem 2 / rival", issue: "f=0 fails for ordinary fixed-step rounding too, so f != 0 (including the M vs M/4 case) does not identify the scale-state feedback the task asks about", fix: "Split f into a fixed-scale rounding part and a scale-refit part, and use fixed-scale or FP-state-scale rounding as the rival"}]
counterexample: "None to Theorems 2-4. Against the necessity claim and the 0 bound: 2 bit, unit weights, empty queue, a=1, beta=0, v=0, S_0=9(1+2^-14)J (J all ones). Then r=3, c=1, O_t=9J, xi_t=-9*2^-14 J; actual R_t~1 while the f=0 path gives R_4095~0.75. D_T^fb=-T*xi has norm about 0.25||S|| and is identified by the inputs and the codec formula without a recorded second carry"
scope: "Theorems 2-3: exact for one head under fixed-input solo replay with a common queue (A1-A2). Theorem 4: the growth identity needs only A1-A2 and V>0; pass/forbid and the DP need A3-A4 and hold only up to the T covered. Theorem 1: only when aggregates are given and the codec map is not used. Measured support is one L22 h16 trace, 4095 writes, 2 and 3 bit. Excludes original batch runs, free generation, 16384 tokens, and all 7 MB cells as new decisions (0 differ from the screen)"
open: [{assumption: "A3 as a pass condition for the widths the screen actually uses (4 bit on (19,14),(19,15),(22,16),(22,17))", decision_it_changes: "Whether E-0146 screened A is itself feasible, the only listed route to a different equal-byte plan", cheapest_check: "Measurement: the E-0148 solo replay harness with these heads at 4 bit, logging R_t at every prefix, first to 4096 and then to 16384 tokens. A crossing forbids the cell on that path; no crossing does not certify it"}, {assumption: "A3 on the captured path (sizes of xi_t, delta nu_t, f_t)", decision_it_changes: "Whether L22 h16 growth is attributed to carry feedback, and so whether CSX-1 is worth reopening; not the current plan", cheapest_check: "Data in hand if the E-0148 captured q,k,v,g,beta, queue and S_0 were kept: recurse P_t, apply Q_b to Z_t^0, and compare ||P_t+U_t+E_t^exo|| with 10||S_t||. No model run. If not kept, recapture that one trace"}, {assumption: "f reflects scale refit rather than ordinary rounding", decision_it_changes: "Whether a scale-feedback term, rather than a generic repeated-rounding term, belongs in the cost", cheapest_check: "On the same captured inputs, recompute the write with r,c taken from the reference carry and compare the propagated f sums; report clipping separately"}, {assumption: "A4", decision_it_changes: "Whether a fixed-input feasible set supports a deployed plan", cheapest_check: "Argument: list the donors the constrained DP changes and check whether any sits upstream of the restricted heads"}, {assumption: "A1", decision_it_changes: "Whether solo results transfer to batch serving", cheapest_check: "Data in hand: E-0142's 17% batch match already limits the scope to solo replay"}]
predictive: "not ready: the only held-out test (block intervals) failed at 0/8 and 1/8 with a 3-bit false pass; the growth rates are post-hoc; the M vs M/4 number is derived but not run and only beats an f=0 rival that ordinary rounding also violates. Missing: numerical y_t, n_t, b_t from the captured inputs, a held-out head, width or document predicted before measurement, a fixed-scale rounding rival's number for the same cell, and one equal-byte cell where the choice differs from Eq. 8 and the E-0146 screen"
```
