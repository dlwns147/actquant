**Verdict: gap, at step 11.** Steps 1–10 hold, including the growth bound and the deletion comparison. Step 11 uses an adjoint that is not Eq. 8's write-back adjoint, so the new price is not in Eq. 8's currency, and the sign of ΔC can flip. The fix is short. PARK stands either way, because nothing in the records supports the exchange.

## 1. Steps

| Step | Result |
|---|---|
| 1–5 | Correct. The 2-bit and 3-bit reductions of 8,821 and 23.1 recompute. |
| 6 | Correct. Beating deletion needs 0 < R < 2ρ ≤ 2. |
| 7–8 | Correct. The radius is κ√f_t, and the P errors 0.99216 and 0.98425 recompute. |
| 9 | Correct under A4: 8,192 = 6,144 + 2,048 bytes, and 4.44944 b/value. |
| 10 | Correct identity. |
| **11** | **Gap**, see below. |
| 12 | The expansion (35) is correct. The claim that one injection reduces to Eq. 8 inherits the step 11 error. |
| 13 | The DP is correct for given costs. The gates around it are not (section 4). |
| 14 | 5,417, 7,809.36 and 5,417 + 2c are correct, and so is the non-identification claim from two crossings. |
| 15–16 | The interval [24.6, 50.8] recomputes, and the accuracy argument is correct. |

**The gap at step 11**
- `literature/frontier.md:20` gives Eq. 8's adjoint as G^wb(t−1) = AᵀJ, with J = qgᵀ + G^wb. The write at time t therefore affects only readouts after t.
- Eq. (30) is G_i = F_i + A_{i+1}ᵀG_{i+1}. That is J, not G^wb, because it also charges the write for the readout at its own step.
- Section 2.1 warns that the readout may come from the pre-storage state, but step 11 does not realign for it.
- With that order the first-order loss is Σ⟨G_i − F_i, J_i⟩, so Eq. (31) has an extra Σ⟨F_i, J_i⟩.

**To close it:** use G^wb_T = 0 and G^wb_i = A_{i+1}ᵀ(F_{i+1} + G^wb_{i+1}) in Eqs. (30)–(39). Alternatively, show that the deployed readout uses the state after storage, and stop calling the price Eq. 8's currency. The frontier equations come from summaries, so check the order against the paper and the kernel.

## 2. Counterexample

I found none to the growth bound, the error reduction or the deletion condition. This one is against the claim that the price is in Eq. 8 units:
- **Setup:** scalar state, A = 1, F_{T−1} = 0 and F_T = 1. Plan A has one injection, J_T = 2. Plan C has one injection, J_{T−1} = 1.
- **Eq. (36):** 2NΔC = 1 − 4 = −3, so it prefers C.
- **Write-back adjoint:** G^wb_T = 0 and G^wb_{T−1} = 1, so 2NΔC = 1 − 0 = +1, and it prefers A.

This shows that the formula can reverse the choice. It does not claim the real codec produces these injections.

## 3. Assumptions

- **A1–A3:** used and plausible, but A2 and A3 are untested. The path comparisons cover forced replay only.
- **A4:** supported for existing widths. The new column array is unmeasured.
- **A5:** affects only the 33.1 check.
- **A6, A8, A9:** correctly labelled as hypotheses.
- **A7:** needs the step 11 fix. It also needs the injection at every write, because cross terms cannot be formed from Eq. 8's 64 sampled snapshots.

## 4. Consequences

PARK and keeping (22,16) at (4,0) follow from the lack of evidence. The gates for reopening do not follow from the theorems:

- **The 4-bit gate is too loose.** The derivation parks STC-1 if max R_t^A ≤ 10. By its own Eq. (16), any R_t^A ≥ 2 already means 4 bit is no better than deletion at that step. A 4-bit path with R between 2 and 10 would pass as "stable" while a zero-code state does at least as well. R ≤ 10 also does not show that A beats C.
- **C is not the right candidate to test.** C stores four accurate columns but uses them only for the radius. Putting them into the readout costs no bytes and leaves the carry unchanged. In ideal arithmetic, the error in those columns becomes zero and the others stay the same. This version, C⁺, is never worse than C, so a failure of C does not reject the control.
- **The baseline is too weak.** Step 8 shows that P is never worse than deletion, and it uses 2,048 of C's 8,192 bytes. The gate should include D_P, not only 1 and D_A.
- **The replay is not screened A.** E-0148 keeps the other heads at DB7 widths. Changing only L22 h16 to 4 bit leaves the other three risk heads at 2 bit.

## 5. Value

- **Novelty:** not `known`. The independent-column certificate is not in the supplied literature or earlier derivations. The error expansion and adjoint sum are standard, as the author says.
- **What it adds:** the useful new result is the deletion test R < 2ρ, which also applies to the rival's 4-bit head. The current decision is the same as the existing screen's.
- **Feasibility answers:** withdrawing the +2.99 pt forecast is right. The missing inputs are stated honestly, but they are the ones the decision needs.

## 6–7. Open assumptions and readiness

The ranking is in the block. The forecast is not ready:
- The 4-bit crossing, D_C, D_A and ΔC have no informative value or range.
- The only held-out number, 33.1, tests A5 and was already public.
- The rival has only a pass/fail hypothesis, not a number.

```proof_review
verdict: "gap"
points: [{at: "step 11 (Eqs. 30-31; carried into steps 12-13, Eqs. 33-39)", issue: "G_i = F_i + A_{i+1}^T G_{i+1} includes the readout at the write's own step. Eq. 8's adjoint, as given in literature/frontier.md:20, is G^wb(t-1) = A^T(q g^T + G^wb), which excludes it. The path price is therefore not in Eq. 8's currency, the single-injection reduction to Eq. 8 fails, and the sign of Delta C can flip", fix: "Use G^wb_T = 0 and G^wb_i = A_{i+1}^T(F_{i+1} + G^wb_{i+1}) throughout, or show the deployed readout uses the post-storage state and drop the Eq. 8 equivalence. Check the order in the paper and the kernel"}, {at: "consequence (section 7.2, A9 gate)", issue: "Parking on max R_t^A <= 10 contradicts step 6: any R_t^A >= 2 already makes 4 bit no better than deletion at that step. R <= 10 also does not show A beats C", fix: "Gate on K_t^A, e_t^A and D_A against deletion and P. Log <S_t,X_t> and the readout error with R_t; keep R > 10 only as an alarm"}, {at: "step 8 / A6 / obligation 2", issue: "C is weakly dominated at equal bytes by C+, which puts the four stored columns into the readout and leaves the carry unchanged. Ideal error is zero in those columns and unchanged elsewhere. Failure of C therefore does not reject the control", fix: "Make C+ the candidate, or show why the stored columns cannot be read out"}, {at: "step 6 / Eq. 19 gate", issue: "The gate D_C < min(1, D_A) uses deletion as the cheap baseline, but step 8 proves P is never worse than deletion and it uses only 2,048 of the 8,192 bytes", fix: "Require the candidate to beat min(D_P, D_A)"}, {at: "A9 / obligation 1", issue: "The E-0148 harness keeps all other heads at DB7 widths. Changing only L22 h16 to 4 bit leaves the other three risk heads at 2 bit, so the inputs are not those of screened A", fix: "Run the replay under the full screened A plan to 16,384 writes, logging all four risk heads"}]
counterexample: "None to the growth bound, error reduction or deletion condition. Against the Eq. 8 currency claim: scalar state, A=1, F_{T-1}=0, F_T=1; plan A has only J_T=2, plan C has only J_{T-1}=1. Eq. 36 gives 2N Delta C = 1-4 = -3 (prefers C); the write-back adjoint gives 1-0 = +1 (prefers A)"
scope: "Growth bound: left-acting GDN heads along the controlled run's own inputs, T<=16384, given a verified delta_t and a checked packed norm (A1-A3); otherwise only Eq. 9. Error reduction and comparisons with A, Z and P: the same inputs (forced replay), not free generation, and post-storage states. Byte exchange: conditional on A4 for the new column array. Path price: a valid first-order proxy only if the readout uses the post-storage state; not Eq. 8's currency as written. No claim on retained signal, accuracy or gain over screened A"
open: [{assumption: "A9, restated: 4 bit on (22,16) under screened A stays better than deletion, not merely R<=10, up to 16,384 writes", decision_it_changes: "Whether (4,0) is worth its bytes and whether STC-1 reopens", cheapest_check: "Measurement: one solo replay under the full screened A plan to 16,384 writes, logging R_t, <S_t,X_t> and readout error for the four risk heads. If the E-0148 inputs were kept, the first 4,095 writes can be recomputed offline on the DB7 inputs as a preview"}, {assumption: "A6 for C+: 3 bit plus spliced columns beats both P and (4,0)", decision_it_changes: "Whether the 8,192 bytes go to the control, to 4 bit, or are mostly freed", cheapest_check: "Measurement on the same captured inputs: aggregate state and readout squared error for A, C, C+, P and Z"}, {assumption: "A7 with the corrected adjoint", decision_it_changes: "The sign of Delta C, and so whether the DP picks the exchange", cheapest_check: "Argument first: confirm the read/write order in the kernel and Eq. 8. Then one reference backward pass with every write's injection for A, C+ and U, compared with the readout ranking"}, {assumption: "A8, f_t>=1/64 on every prefix", decision_it_changes: "Whether r=4, kappa=8 is admissible or shrinks a healthy state", cheapest_check: "Data in hand if the captured inputs and S_0 were kept: recurse S_t in float64 and compute min f_t, then repeat on a second window"}, {assumption: "A3", decision_it_changes: "Whether the bound holds for the packed codec", cheapest_check: "Unit test with a cancelling queue, scale underflow, and the write after a zero state"}, {assumption: "A4", decision_it_changes: "Whether (4,0)->(3,4) is equal-byte", cheapest_check: "Count the packed layout bytes including the column array, alignment and metadata"}, {assumption: "A2", decision_it_changes: "Whether R<=8 or only the relaxed Eq. 9 can be claimed", cheapest_check: "Argument: a rounding bound for the FP32 column recursion, checked against float64 on captured inputs"}, {assumption: "A5", decision_it_changes: "None in the plan", cheapest_check: "Predict the endpoint on an independent non-benchmark window before running it"}]
predictive: "not ready: there is no informative number for the 4-bit R_t or crossing time, D_A, D_C or Delta C. The stated ranges are logical limits, and the C bound is enforced by construction. The only held-out fact (33.1 in [24.6,50.8]) tests A5 retrospectively on one window, not the control. Missing: measured f_t, per-write injections and write-back adjoints, a 4-bit path, a held-out fact that tests the control, and a rival number for the same quantity"
```
