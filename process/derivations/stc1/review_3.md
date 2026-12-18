**Verdict: gap, at step 12 (Eq. 37, carried into Eqs. 38–39).** The step 11 repair is correct, and the growth bound, the deletion condition and the byte arithmetic all hold. The new direct-output term, however, double-charges C⁺ for errors that step 8 proves are zero. This can reverse the sign of ΔC, which is a reopening gate. PARK stands either way, because no record supports the exchange.

## 1. Steps

| Step | Result |
|---|---|
| 1–4 | Correct, including the relaxed bound (8) and the recursion (9). |
| 5 | Correct; 8,821 and 23.1 recompute. Deletion gets a stronger guarantee (section 5). |
| 6–8 | Correct: deletion condition, radius 8√f, and C⁺ dominating C in ideal arithmetic. |
| 9 | Correct under A4; 8,192 bytes and 4.44944 bits/value recompute. |
| 10 | Correct identity. |
| 11 | **The earlier gap is closed.** Eq. (30) matches the adjoint in `literature/frontier.md:20`, and (27)–(31) follow because d_t is defined as the exact residual. The cited kernel lines are not in this folder, so I did not check them. |
| **12** | Eqs. (32)–(36) are correct as definitions and algebra. **Eq. (37) is the gap.** |
| 13 | The DP is correct for given additive costs, but it inherits the wrong C⁺ cost. |
| 14–16 | 5,417, 7,809.36, 5,417 + 2c, [24.6, 50.8] and the accuracy argument all check. |

**The gap**
- In a selected column, C⁺ outputs the exact value. By Eq. (27), its direct residual d_t is therefore exactly minus the propagated storage error.
- Eq. (37) squares the storage part and the direct part separately and drops their cross term. For C⁺, that cross term is the whole cancellation.
- The price therefore charges the selected columns twice for an output error of zero. It can rank C⁺ below C, although step 8 proves D_C⁺ ≤ D_C.
- A7 states this omission openly, but for C⁺ it contradicts Eq. (18). It is not a small-error approximation there. Section 9's claim of an "exact condition" for reversal does not follow.

**To close it:** left action keeps the columns separate, so stored errors in selected columns reach only selected outputs.
- Price C⁺ with H_i(I−Π) and (I−Π)d_t, plus the small FP32 column error.
- Alternatively, add the storage and direct contributions per output column before squaring, for every candidate.

## 2. Counterexample

I found none to the stated theorem. This one is against the exchange rule (38)–(39):

- **Setup:** A_t = I, D_t = 0, T = 2, and S_t is the all-ones matrix. The only readout is q_2 = e_1, and g_2 is 1 on one selected column and 0 elsewhere.
- **Injections:** there is one, at write 1, in row 1 of that column: 0.10 for C and C⁺, and 0.12 for A.
- **Conditions:** f = 1/32, and the radius is about 181 against ‖S‖ = 128, so the control accepts the state and A8 holds.
- **True result:** C⁺ has zero output error and zero first-order loss change. A has an error of 0.12. C⁺ passes both parts of Eq. (19).
- **Eq. (37):** 2N·C_path is 0.0100 + 0.0100 = 0.0200 for C⁺, 0.0100 for C and 0.0144 for A. So 2NΔC = **+0.0056**, and the rule picks A.
- **Corrected price:** 0 − 0.0144 = **−0.0144**, which picks C⁺.

This shows that the rule can reverse the choice. It does not claim the real codec produces these injections.

## 3. Assumptions

- **A1–A3:** used and plausible. A2 and A3 are untested, and comparisons between paths cover forced replay only.
- **A4:** conditional. A running δ_t also needs storage unless it is a fixed function of t.
- **A5:** affects only the 33.1 check.
- **A6, A8, A9:** correctly labelled as hypotheses.
- **A7:** false by construction for C⁺ in its "no storage–direct cross term" part. It remains a possible proxy where d_t is not built to cancel the storage error.

## 4. Consequences

- **PARK and (4,0):** these follow from missing evidence, not from the price.
- **ΔC gate:** it can wrongly block C⁺, as shown above.
- **State half of Eq. (19):** it has the same flaw. It charges C⁺ for stored selected columns that are never read, while P gets those columns as exact. If the injection above were 0.13, C⁺ would fail against A on state error with a perfect output. Use the effective state X(I−Π) + ŶP_Iᵀ instead.
- **Byte use:** those unread 3-bit codes take 4·128·3/8 = 192 bytes. A layout without them needs about 8,000 bytes, so (3,4) as written is not the tightest version of C⁺.

## 5. Value

- **Novelty:** not `known`. The independent-column norm certificate is not in the supplied literature or earlier derivations. The error expansion and adjoint are standard, as the author says.
- **The numerical gain does not support the control.** Deletion has e = 1, so its guaranteed reduction is R − 2: 8,829 at 2 bit and 31.1 at 3 bit. That beats the control's 8,821 and 23.1 with no code bytes. P has the same guarantee in ideal arithmetic.
- **Feasibility answers:** they are honest about the missing inputs. Those inputs are the ones the decision needs, so the forecast is not ready.

## 6–7. Open assumptions and readiness

The ranking is in the block. The forecast is not ready:
- D_A, D_C⁺, D_P and ΔC have no informative value.
- The control's bound is enforced by construction, so it does not test usefulness.
- The only held-out number, 33.1, tests A5 after the fact on one window.
- The rival has no number for any shared quantity.

```proof_review
verdict: "gap"
points: [{at: "step 12 (Eq. 37, carried into Eqs. 38-39 and the step 13 cost)", issue: "In the selected columns C+ has zero ideal output error, so by Eq. 27 d_t is exactly minus the propagated storage error. Eq. 37 squares the two parts separately and drops the cross term that cancels them. C+ is charged twice for zero error, can be priced above C despite Eq. 18, and the sign of Delta C can flip", fix: "Price C+ with H_i(I-Pi) and (I-Pi)d_t plus the FP32 column error, or sum storage and direct contributions per output column before squaring, for all candidates. Then show C_path(C+) <= C_path(C) in ideal arithmetic"}, {at: "A7", issue: "The omission of the storage-direct cross term contradicts step 8 for the main candidate; it is not a small-error approximation there", fix: "Remove that omission for C+ and keep A7 only for cross-coordinate terms"}, {at: "consequence (Eq. 19 state gate, section 7.2)", issue: "D^S for C+ counts stored selected columns that are never read, while P is credited with the same columns as exact. C+ can fail the gate with a perfect output", fix: "Use the effective state X(I-Pi) + Yhat P_I^T in D^S for C+, or gate on readout error only"}, {at: "step 5 / predictions", issue: "The guaranteed reductions 8821 and 23.1 are weaker than deletion's R-2 = 8829 and 31.1, which needs no code bytes. They do not support spending bytes on the control", fix: "Report the deletion and P guarantees beside them and do not use them as evidence of benefit"}, {at: "step 9 / A4", issue: "C+ never reads the 3-bit codes of its selected columns (192 bytes), so (3,4) is not its tightest layout. A running delta_t may also need storage", fix: "Count a layout without those codes (about 8000 bytes plus metadata) and let the DP use the freed bytes"}]
counterexample: "None to the stated theorem. Against the exchange rule: A_t=I, D_t=0, T=2, S_t all ones, q_2=e_1 the only readout, g_2=1 on one selected column and 0 elsewhere; one injection at write 1 in row 1 of that column, 0.10 for C and C+, 0.12 for A. C+ has zero output error and passes Eq. 19, yet 2N C_path = 0.0200 (C+), 0.0100 (C), 0.0144 (A), so 2N Delta C = +0.0056 and the rule picks A. The corrected price gives -0.0144 and picks C+"
scope: "Growth bound: left-acting GDN heads along the controlled run's own inputs, T<=16384, given a verified delta_t and a checked packed norm (A1-A3); otherwise only Eq. 8 of the derivation. Error reduction and comparisons with A, P and Z: the same inputs (forced replay), not free generation. C+ and P dominance: ideal arithmetic, with an added FP32 column error in practice. Byte equality: conditional on A4. Write-back adjoint and Eqs. 27-31: valid at fixed inputs. The C_path exchange rule does not hold for C+ as written. No claim on retained signal, accuracy or gain over screened A"
open: [{assumption: "A9: 4 bit on the four risk heads under screened A beats deletion and P up to 16384 writes", decision_it_changes: "Whether (4,0) is worth its bytes and whether STC-1 reopens", cheapest_check: "Measurement: one solo forced replay under the full screened A plan to 16384 writes, logging R_t, K_t, e_t and readout error for the four heads"}, {assumption: "A6: C+ beats A, P and Z in readout error and in effective-state error", decision_it_changes: "Whether the bytes go to the control, to 4 bit, or are mostly freed by P", cheapest_check: "Measurement on the same captured inputs: aggregate readout error for A, U, C, C+, P and Z, with the spliced state used for C+"}, {assumption: "A7 after the column correction", decision_it_changes: "The sign of Delta C and so whether the DP picks the exchange", cheapest_check: "Argument first: rewrite Eq. 37 with the selected columns removed. Then one reference backward pass with every write's H_t and d_t, compared with the readout ranking"}, {assumption: "A8: f_t>=1/64 and 8L_t>=||S_t|| on every prefix", decision_it_changes: "Whether r=4, kappa=8 is admissible or shrinks a healthy state", cheapest_check: "Data in hand if the E-0148 captured inputs and S_0 were kept: float64 recursion and min f_t, then a second window"}, {assumption: "A3", decision_it_changes: "Whether the bound holds for the packed codec", cheapest_check: "Unit test with a cancelling queue, scale underflow and the write after a zero state"}, {assumption: "A4", decision_it_changes: "Whether (4,0)->(3,4) is equal-byte, and what a layout without the unread codes frees", cheapest_check: "Argument: count both packed layouts, including columns, alignment, delta_t and other metadata"}, {assumption: "A2", decision_it_changes: "Whether R<=8 or only the relaxed bound can be claimed", cheapest_check: "Argument: a rounding bound for the FP32 column recursion, checked against float64 on captured inputs"}, {assumption: "A5", decision_it_changes: "None in the plan", cheapest_check: "Lock the endpoint interval on an independent non-benchmark window before running it"}]
predictive: "not ready: no informative number for the 4-bit path, D_A, D_C+, D_P or Delta C. The control bound is enforced by construction, and its guaranteed error reduction is weaker than deletion's. The only held-out fact (33.1 in [24.6,50.8]) tests A5 after the fact on one window. Missing: a corrected C+ price, measured f_t, per-write H_t, d_t and write-back adjoints, a 4-bit path, a held-out fact that tests the control, and a rival number for the same quantity"
```
