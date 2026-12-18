**Verdict: gap at step 4.** The theorem itself (exact clamped table plus margin test) is correct, and I found no counterexample to it. Step 4 states the wrong Eq. 8 weight for the gradient the author chose, so the answer to "what does Eq. 8 leave out" is incomplete in a way that affects the decision. The forecast is not ready: the live margin cannot be known for a plan without the live replay it is meant to replace.

## 1. Steps

| Step | Result |
|---|---|
| 1–2 | Correct. I re-derived η = e^b + D^q + N^q and ρ = (D^q)ᵀq from the stated read and store order, and the unrolled sum and norm bound hold. The kernel file is not in this folder, so the line references are unchecked. |
| 3 | Correct: RMS Jacobian, head sum before squaring, and the factor n for coherent groups. |
| **4** | **Gap**, see below. |
| 5 | Correct. Exact replay makes f_t unnecessary. Separating feedback still needs a second codec evaluation. |
| 6 | The table, the token-local backward and Var(XX′) are correct. The sparse option has no usable error estimate. |
| 7 | Correct but looser than necessary, see below. |

**The gap in step 4**
- The C_w block Σ_t K_{t,i,c}K_{t,i,d}/T requires K to contain the token-local gradient g_{ℓ,t} = ∂loss_t/∂y_{ℓ,t}.
- The step then gives the Eq. 8 weight as (Σ_t K_{t,i,c})²/(2N) with the same K.
- Eq. 8 uses the gradient of the summed sequence loss. Its read sensitivity is g_{ℓ,t} + Σ_{τ>t} ∂loss_τ/∂y_{ℓ,t}, which includes paths through later KV and state reads. Step 6 deliberately cuts those paths.
- **Example:** a write is read at t, has no effect on loss_t, and changes loss_{t+1} through a higher layer's KV. Then Σ_t K = 0, but the Eq. 8 weight is positive.
- **Why it matters:** C_w assigns this error zero cost, and Eq. 8 does not. An opposite ordering can therefore come from something C_w omits, not from accumulated cross terms that Eq. 8 omits.
- **To close it:** define K^loc and K^full separately, put K^full in the Eq. 8 weight, and list the future-token paths as a C_w omission. The theorem does not use this formula, so it survives.

**The margin in step 7 can be sharpened**
- The stated test needs Ĉ_A − E_A > 0. It can never certify a reversal once ε_A ≥ (√2 − 1)√Ĉ_A, about 41 % of the clamped norm.
- The triangle inequality gives a weaker sufficient condition: √Ĉ_A − √Ĉ_B > ε_A + ε_B.
- **Example:** with Ĉ_A = 1, ε_A = 0.5, Ĉ_B = 0.04 and ε_B = 0.1, this condition certifies the order (0.8 > 0.6). The author's test fails (0.96 < 1.25 + 0.05).

**The sparse probe in step 6**
- With n comparable sources of random sign and uniform sampling, σ² is about nμ². The relative standard deviation of XX′ is then about n per read.
- Here n is the number of live head-write pairs. Unless that number is small, or the sampling is close to p ∝ |v|, the sparse route is not a cheap forecast.

## 2. Counterexample

I found none to the statement. The fixture is correct: the Eq. 8 ratio is 2:8, C_w is 4/T against 0, and the gap is 0.00024414. Its residuals are chosen freely, so it shows a reversal is possible, not that the codec produces one.

## 3. Assumptions

- **A1:** plausible for clamped replay.
- **A2:** exact when residuals are retained. The bounded version is likely useless for 2-bit growth heads. E-0148 p1 reports ‖X‖/‖S‖ = 8,831 on L22 h16 at 2 bit, far outside a linearized readout. The first-order loss reading of g is also doubtful there.
- **A3:** this carries the decision, and it is circular as written.
  - ε_P bounds the live trace error of plan P. The proposed way to get it is a live replay of P, which already gives C_w(P).
  - Carrying ε from pilot plans to other plans needs a uniformity assumption that is not stated.
  - E-0152 p5 makes a small ε doubtful. Exchanges redraw shared downstream error, and the net change D is only about 4–9 % of the movement M.
- **A4:** controlled by design.

## 4. Consequences

- The table can rerank plans by **clamped** C_w. Neither the live order nor any accuracy gain follows.
- The author correctly says that no sign follows for the 7 MB plans or for D82 against DG82. Neither answer (a) nor (b) in the task is established.
- Keeping Eq. 8 for now does follow.

## 5. Value

- **The margin test is not new.** `earlier/cak1.md` step 8 already has |C − Ĉ| ≤ [2δ‖V̂‖ + δ²]/(2N) and the rule Ĉ(p) + ε_p < Ĉ(p′) − ε_p′. Its steps 4–5 have the signed cross terms and the equal-energy coherent/alternating example. The derivation lists the margin test as an addition and does not cite cak1.
- The recurrence is STEPQuant's, as the author says.
- **What is new** is the per-head, per-width signed table at the same read, with exact PW timing. It is useful but modest. Under clamping, one all-heads replay per width fills it, so the number of replays is the number of distinct widths, not the number of plans.

## 6–8. Design and readiness

- **Archive test:** E-0153 p3 can detect a Spearman gain of only about +0.26 over Eq. 8 2K (0.639), so confirmation needs about 0.90. The design does not use this limit. A moderate gain would be unresolved, yet the design would drop C_w for failing the archive comparison.
- **Forecast:** there is no number in C_w units for any real plan. The only signed forecast (DG82 below D82) is labelled a judgment. No fact is predicted out of sample, and neither D̂ nor the clean rival's D_0 has a value.

```proof_review
verdict: "gap"
points: [{at: "step 4", issue: "K must contain the token-local gradient for the C_w block, but the Eq. 8 weight is then written as (sum_t K)^2/(2N) with the same K. Eq. 8 uses the summed-loss adjoint, which includes future-token paths that step 6 cuts. The formula can be 0 where the Eq. 8 weight is positive, so a rank reversal may come from what C_w omits", fix: "Define K_loc and K_full, use K_full in the Eq. 8 weight, and list future-token sensitivity as a C_w omission. Report the score with both gradients"}, {at: "A3 / consequence", issue: "eps_P for the live trace is obtained only by live replay of plan P, which already measures C_w(P). Using pilot values for other plans needs an unstated uniformity assumption, and E-0152 p5 (shared downstream redraw) makes a small eps doubtful", fix: "State a transfer assumption for eps over plans and test it on held-out plans, or limit the certificate to clamped C_w and call live C_w a measurement"}, {at: "step 7", issue: "The margin D_hat > E_A+E_B can never hold once eps_A >= (sqrt2-1)*sqrt(C_hat_A)", fix: "Use the weaker sufficient condition sqrt(C_hat_A)-sqrt(C_hat_B) > eps_A+eps_B"}, {at: "step 6 (sparse option)", issue: "With n comparable random-sign sources and uniform sampling, the relative sd of XX' is about n per read, so no cheap forecast is shown", fix: "Give the number of reads needed as a function of n and p, or drop the sparse option and use one clamped all-heads replay per width"}, {at: "statement / feasibility adds", issue: "The margin test, signed cross terms and equal-energy coherent/alternating reversal are already in earlier/cak1.md steps 4, 5 and 8, which is not cited", fix: "Cite cak1 and limit the addition to the same-read head-width table with exact PW timing"}, {at: "design / deciding test", issue: "E-0153 p3 resolves only a Spearman gain of about +0.26 over Eq. 8 2K (0.639). A moderate real gain would be unresolved but is treated as failure", fix: "Add an unresolved outcome, use the locked p3 set to refute or to confirm only a near-perfect score, and size new plans for a moderate gain"}]
counterexample: "None to the statement. Against the step 4 formula: a write read at t with g_t=0 for loss_t that changes loss_{t+1} through a higher layer's KV gives sum_t K=0 and C_w=0, but a positive Eq. 8 weight"
scope: "Exact for clamped C_w at fixed reference inputs, tokens, W4, K3, cache schedule and codec, with headwise gated normalization and retained arithmetic residuals. Live ordering holds only where a valid eps_P is supplied for each plan. The linearized clean rival is doubtful for 2-bit growth heads (E-0148: ratio 8831 on one head). No claim on future-token loss effects, free generation, accuracy, or the sign at 7 MB or for D82 vs DG82"
open: [{assumption: "A3: the live-minus-clamped trace error is small enough and transfers across plans", decision_it_changes: "Whether the clamped table may rerank plans at all, or only live replay may", cheapest_check: "Measurement: clamped and live teacher-forced replay of two 7 MB plans on one generic 16K stream with same-plan duplicates. Compare eps_A+eps_B with sqrt(C_hat_A)-sqrt(C_hat_B), then repeat on a held-out plan"}, {assumption: "The token-local gradient is an adequate sensitivity (future-token paths do not change the order)", decision_it_changes: "Whether a disagreement with Eq. 8 counts against Eq. 8 or against C_w", cheapest_check: "Measurement: one extra uncut reference backward per stream (E-0138: about 90 s, 29.3 GiB at 16.5K tokens). Rescore the same traces with the full gradient"}, {assumption: "Within-layer head and time cross terms are large enough to change the order", decision_it_changes: "Answer (a) versus (b): pursue C_w or keep Eq. 8", cheapest_check: "Measurement from the clamped table: compare the plan order from the full square with the sum of per-head squares. Time terms need the source expansion"}, {assumption: "Error-dependent writes matter beyond the clean rival", decision_it_changes: "Whether the added write mechanism is kept", cheapest_check: "Measurement: D_hat against D_0 on the same trace for the two pilot plans, reporting the 2-bit growth heads separately"}, {assumption: "A1-A2: kernel correspondence and headwise normalization", decision_it_changes: "Whether one table entry per head and width is valid", cheapest_check: "Unit test: two mixed-width layers reassembled from head replays at prefill, first eviction and a 128-token boundary"}]
design: "unsupported: the clamped table follows from the statement and differs from Eq. 8, but using it to choose plans needs A3, which is circular as written, and the archive test cannot separate a moderate gain from Eq. 8"
predictive: "not ready: missing a number for D_hat, D_0 or eps_P on any real plan, C_w stream variance and a same-plan null, the 16K Eq. 8 table, a held-out fact predicted by the derivation, and the rival's number for the same pair. The only signed forecast (DG82 below D82) is a judgment, and the only numeric one is a constructed fixture"
```
