**Verdict: `known`. Every step of the proof checks out, and I found no counterexample to the statement as written.** Three things limit its value:
- The cost C is CAK-1's cost on a narrower slice.
- The reversal against the gradient rival depends on one chosen label sequence.
- There is no number for Qwen, so it is not predictive yet.

## The point that matters most: the G reversal depends on the labels
A4 fixes both observed tokens to class 1. The teacher gives each class probability 1/2, and Eq. 8 as recorded in `literature/frontier.md` (KV row 3) is an expectation, E[‖ΔK⊙G^K‖₁+‖ΔV⊙G^V‖₁]. The derivation's G drops that expectation.

In the step 5 construction, the gradient on V is 1/2 in size for every label pair. The gradient on K is 1/4 for equal labels and 3/4 for unequal labels.

| Labels | G_A (K3V3) | G_B (K4V2) | G prefers |
|---|---|---|---|
| (1,1), as in A4 | 0.0173 | 0.0268 | A |
| (1,0) | 0.0474 | 0.0284 | B |
| Mean over teacher labels | 0.0324 | 0.0276 | **B, same as C and J** |

Theorem 2 is therefore true under A4, but this example does not show a reversal against Eq. 8 as an expectation.

**The example can be repaired.** Use S = −0.6·X₁ + Y₁ in place of −X₁ + Y₁:
- **G, averaged over labels:** 0.0263 for A and 0.0273 for B, so G prefers A.
- **C:** 4.66e-5 for A and 4.00e-5 for B, so C prefers B.
- **Finite-residual ΔJ:** about −5.5e-6 nat by my hand calculation.
- **O and C₀:** unchanged.

The author would need to redo step 7 with tighter bounds, because the margin is smaller.

## 1. Steps
- **Steps 1–2:** the softmax identity, its linearization and the JSD quadratic form wᵀFw/8 are correct.
- **Step 3:** the residuals −27/448, 1/224, −1/320 and 5/96 are correct, and the payload is 96 B in both plans.
- **Step 4:** a_t ≈ 0.0085. The bounds A < 0.032 and B > 0.049 hold.
- **Steps 5–6:** the path algebra is correct, as are the gradients under A4. ΔC = −2.702e-5 and ΔC₀ = +5.917e-5 are confirmed.
- **Step 7:** H_A, H_B, the JSD series and the 0.008w⁴ bound hold. I get E_A ≈ 2.88e-6 and E_B ≈ 2.7e-7, so the stated ΔJ interval is valid.
- **Step 8:** the Taylor and triangle-inequality argument is correct. The teacher is the same W4 model with bf16 KV, so there is no linear term.
- **Steps 9–10:** these are protocol, not proof. The d/m bound and the cost arithmetic (0.147 and 0.890 GPU-h) are correct.

## 2. Assumptions and scope
- **A2** is a constructed linear readout. Nothing transfers to the Qwen checkpoint, as the author says.
- **A3** has no usable b_t or M_t for the real model. Theorem 3 is a conditional certificate with no known instance there, the same limit the `ksm1` review found.
- **A5** holds only in the ledger. E-0149 p1 used fake quantization and did not measure the arena.
- **Fixed-history JSD** is the only target. In p1 the mixed plan had worse JSD but slightly lower NLL, so accuracy does not follow.

## 3. Value
- **Theorem 1 and C:** CAK-1 already has them. Its statement gives the signed Fisher form for r=q, its step 5 gives the cross terms, and its step 7 gives JSD₂ = C₂/4.
- **Theorem 3:** this is CAK-1 step 8's rule of separating two plans by more than their error bounds.
- **Theorem 2:** `ksm1` Theorem 3 already built a g128 reversal at equal bytes against local distortion. The new pieces are the K-for-V exchange and the comparison with G, and the latter has the label problem above.
- **Strongest rival:** the author concedes that the full output-Fisher form equals C. The derivation therefore separates C only from weaker proxies.

I did not check the external paper passages, because I read only this folder.

## 4. Decision and design
"Not excluded mathematically" follows for the A4 version of G. The task asked for more: a cost that predicts the direction of real exchanges, plus the rivals' numbers. Neither is given.

The 15-exchange screen is a reasonable next measurement, but it has four problems:
- **It may not separate the models.** If error scales as 1/(2^b−1), a quadratic cost without cross terms prefers K4V2 over K3V3 only when the K weight exceeds about 5.7 times the V weight. K2V4 needs the reverse. Most signs may therefore be "K3V3 is better" under every model.
- **The simplest baseline is missing.** A constant "K3V3 always wins" rule must be scored too.
- **C₀ is undefined on the real network.** The derivation does not say which paths count as "direct" across layers, later KV writes and recurrent state. Its PARK rule for state transfer depends on this.
- **O's weighting across layers is not fixed.** The rank comparisons depend on it.

## 5. Predictive readiness
Not ready. The only derived numbers are the toy values and the ledger bytes, and the real ΔJ is declared unidentified.

One available comparison was also missed. A key-only DEFECT score favors K4V2, because K error falls and V is not priced. E-0149 p1 measured K4V2 as worse by +0.00228 nat. That is a sign test on one document that C, O and G should also face.

```proof_review
verdict: "known"
points: [{at: "A4 / step 5 / statement (Theorem 2)", issue: "G(B)>G(A) depends on fixing both labels to class 1. Eq. 8 in frontier KV row 3 is an expectation. Averaged over the teacher's own labels (p=1/2), the same construction gives G_A=0.0324 > G_B=0.0276, so G agrees with C and J and there is no reversal against that rival.", fix: "Define G with the expectation over labels or calibration samples and use S=-0.6*X1+Y1: G_A=0.0263 < G_B=0.0273, C_A=4.66e-5 > C_B=4.00e-5, finite-residual dJ about -5.5e-6; O and C0 unchanged. Redo step 7 with tighter bounds."}, {at: "statement (Theorems 1 and 3)", issue: "C is CAK-1's r=q signed Fisher cost (statement, step 5) with JSD2=C2/4 (step 7), restricted to KV events. Theorem 3 is CAK-1 step 8's error-separated ranking. ksm1 Theorem 3 already gives a g128 equal-byte reversal against local distortion. The author concedes that the full output-Fisher rival equals C.", fix: "Present C as the KV slice of CAK-1. Claim only the K-for-V single-event reversal against label-averaged G, or derive a prediction CAK-1 does not give."}, {at: "consequence", issue: "The task asks for a cost that predicts the direction of real equal-byte exchanges, with rival numbers. The statement shows only that a reversal can exist in a constructed linear model.", fix: "Limit the consequence to 'not excluded mathematically'. Compute C, C0, O and G on Qwen before any claim about exchanges."}, {at: "step 9 (design)", issue: "With error proportional to 1/(2^b-1), a quadratic cost without cross terms prefers K4V2 only if the K/V weight ratio exceeds about 5.7, so most signs may be identical under all models. No constant 'K3V3 wins' baseline is scored. C0's direct paths on the real network and O's cross-layer weighting are undefined, yet the PARK and rank rules use them.", fix: "Add the constant baseline, define the path split for C0, fix O's layer weights, and lock all scores first. Stop if no strict disagreement remains."}, {at: "feasibility / rival", issue: "Key-only DEFECT has a determinate sign on p1: it favors K4V2, while the measured change is +0.00228 nat against K4V2. The derivation does not report this.", fix: "Report it, and use p1 as a sign and magnitude retrodiction for C, O and G."}, {at: "A3 / step 8", issue: "No usable b_t or M_t exists for the real model, so Theorem 3 certifies no Qwen exchange.", fix: "Treat C as an uncertified forecast and report its residual against measured JSD."}]
counterexample: "None to the statement under A1-A5. Outside A4, replacing the fixed (1,1) labels with the teacher's label distribution makes G rank B below A in the author's construction, which removes the claimed reversal against expected Eq. 8."
scope: "Existence in a constructed causal linear-readout model with g128 affine codecs, fixed history, the same-W4 bf16-KV teacher, and G evaluated on the (1,1) label sequence. Theorems 1 and 3 hold conditionally on the fp32-state slice. No claim about the Qwen checkpoint, free-running accuracy, low-bit state or measured packed memory."
open: [{assumption: "A2/A4 on Qwen: C disagrees in sign or rank with label-averaged G and with O", decision_it_changes: "whether the KV line continues or is PARKed", cheapest_check: "one calibration document: shadow residuals, one JVP per plan, and backward passes with several teacher-sampled label sets for the 15 exchanges, before any multi-document replay"}, {assumption: "A3: the linearized C tracks measured JSD", decision_it_changes: "whether C can be used as a forecast at all", cheapest_check: "compute C for the two p1 plans on the p1 document and compare with 3.75e-3, 6.03e-3 and their difference +2.28e-3"}, {assumption: "C0: the state path is what matters", decision_it_changes: "whether a transfer term is needed beyond direct output distortion", cheapest_check: "define the path split by argument, then run the same JVP with recurrent-state tangents set to zero"}, {assumption: "A5: equal packed bytes", decision_it_changes: "which exchanges are eligible", cheapest_check: "packed-engine arena and high-water mark for K3V3 and one mixed plan at a 16,384-token reservation"}, {assumption: "A6: between-document variance", decision_it_changes: "whether the held-out test can resolve the predicted differences", cheapest_check: "a small pilot on independent documents, only if the disagreement screen passes"}]
design: "unsupported: the 15-exchange list is an explicit design choice, not a consequence of the theorems, and no allocation differing from the incumbent is derived. The screen is usable once the constant baseline, the C0 path split and O's layer weights are fixed."
predictive: "not ready: no derived numbers for any Qwen exchange, no fitted constants or residual for C, no retrodiction of the p1 fact, no computed O or G values on the same facts, and no between-document variance; the full output-Fisher rival is identical to C, so only weaker rivals can be separated"
```
