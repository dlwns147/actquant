I couldn't do the "start from the first trial" step: there is no `before.md` or `result.md` in this folder, so no first-trial scores exist to contradict. The causes below rest on the E-0154/0155/0165/0169/0170/0173 records and the raw rows I opened.

## What fails first, and where it doesn't

- **The loss is almost all capped answers, not wrong ones.** Against DB7, HX1017 cut caps by 14.78 / 9.71 pp, which is about all of its +14.09 / +9.80 gain. Accuracy on finished answers stays at 96.9–97.9% for both plans (E-0169 p5).
- **The raw caps are failures to stop, not failures to reason.** In `pairs12_169.txt`, the capped HX1017-nearest rows for 1003, 1037 and 1091 already contain the answer ("4 < log < 5… a and b are 4"; "So h = 4. Let's verify… Wait"). They then keep re-verifying until the cap. DB7 finishes correctly on the same seed for 1003 and 1037. So outcomes flip in both directions item by item, and the plan only shifts a rate.
- **Ruled out:**
  - KV masking. Whole-plan replay with K3 on and off agrees at Spearman 0.997, and only 1 of 12 misorders changes sign (E-0155 p2).
  - A few dominant tokens. Taking them out leaves 10 of 12 misorders wrong (E-0154 p2).
  - Codec coherence as the whole story. If quad made the errors white enough for Eq. 8, DB7 should win under quad. HX1017+quad still leads by 9.4 / 15.2 pp.
- **Not a width effect:** finished-but-wrong answers. These are DB7+quad on ZebraLogic (85.7%) and HX1017+quad on MATH (92.75%). Rows 1044 and 105 contain the correct boxed answer but are recorded 0, so the scorer is suspect there.

## C1: Eq. 8 prices average token error, but the score is lost through a rate of stopping

Eq. 8 adds up each head's write residual, weighted by the gradient of the mean teacher-forced token loss over 2K tokens. The lost score comes from a different decision: committing to an answer and stopping once the answer is written. That decision comes up at a few late positions, but over a long generation its errors compound. A head whose error slightly lowers the chance of stopping adds little to the average loss, yet raises the cap rate a lot.

Model: cap_{p,c} = exp(−H₀·ρ_p·κ_c). Here H₀ is the stopping hazard summed over a generation, ρ_p is the plan's hazard multiplier and κ_c is the codec's multiplier.

**Prediction: ρ (HX1017 relative to DB7) does not depend on the codec.**
- Nearest, MATH: −ln 0.3167 = 1.150 and −ln 0.4645 = 0.767, so ρ = 1.50.
- That predicts DB7+quad's cap = exp(−(−ln 0.1613)/1.50) = exp(−1.217) = **29.6%**. Observed: 28.71%.
- ZebraLogic: ρ = 1.602/1.209 = 1.325, which predicts 20.5%. Observed: 17.49%.
- A benchmark-free cross-check: E-0169's empty-history missing-exit rates on DeepScaleR (88.086% vs 91.309%) give 0.1269/0.0909 = **1.40**.

C2 instead predicts that ρ follows the whole-plan replay distance ratio. Using HG7 as a stand-in for HX1017, that ratio is only 6.242/5.496 = 1.14, and C2 has no reason to expect ρ to stay the same across codecs.

- **Explains:** 1003, 1037, 1091 (answer present, then a capped loop); flips in both directions; caps as about 100% of the width gap; the 2.88× Eq. 8 reversal (stopping is not the averaged loss).
- **Leaves open:**
  - the exact 869/1,024 tie among three plans in the midpoint selector (could be a harness problem);
  - the 59 MATH cells where quad finished wrong;
  - DB7+quad's ZebraLogic finished accuracy of 85.7%;
  - E-0172's failure to separate HX1017 from R6.
- **Refuted by:**
  - E-0176: fp32 state under K3 does not lower the cap share relative to DB7 state.
  - E-0175: Weyl or stochastic rounding at HX1017 widths gives a cap c_W where DB7's cap under the same codec misses exp(ln c_W / 1.50) by more than about 3 pp.
- **Share:** caps are 73% / 87% of HX1017+quad's remaining errors (16.13 of 22.2; 12.27 of 14.1), **measured**. Caps are about 100% of the HX1017−DB7 gap under nearest, **measured**. Under quad they are 134% / 34% of that gap, **derived**.

## C2: Eq. 8 prices each head with the others clean; the real cost depends on the narrow, drifting layers downstream

Eq. 8 computes the cost of a head with every other head at full precision. The 2.88× price for HX1017 comes from that. But state error concentrates in layers 16–22:
- SR-q replay error in layer 18 is 2761 against 526 for nearest;
- rank-one carry failed exactly in layers 16–21;
- L22 H16 drifts.

An error written in layers 10–17 shifts the k, v and β inputs of those narrow downstream heads, and their rounding and scale feedback (E-0158) amplify it. Widening layers 10–17, as HX1017 does (E-0128 p73: H7 with HG7's layer 10–17 widths gains +17.9 pp; layer 0 alone loses 5.4), therefore pays off downstream. A per-head price computed in isolation cannot see this.

**Prediction:**
- Whole-plan replay ranks the HX1017 type above DB7: 6.242e-3 vs 5.496e-3 (HG7 as stand-in), ratio **1.14**. Eq. 8 ranks them the other way at 1/2.88 = 0.35.
- If layers 18–23 are replayed at fp32, the DB7 / HX1017-type replay ratio should fall to ≤ 1.0, back to Eq. 8's order.
- C1 predicts the ratio is unaffected by which layers are clean, because stopping is not the replay distance.

- **Explains:** E-0154/0155 misorders that sit "between plans that differ in which layers keep precision"; replay getting P50D7 vs HX1017 and H7 vs HX1017 right while Eq. 8 does not; the reversal persisting under quad.
- **Leaves open:** why replay only reaches Spearman 0.715 and why the B1 and E-0165 exchanges came out null (−31e-6, bounds span 0); all finished-wrong effects.
- **Refuted by:** in the same replay, the downstream-clean ratio staying ≥ 1.1. Or: isolated per-head replay costs summed over the plan already rank HX1017 ahead.
- **Share:** it explains the direction of the reversal. The magnitude is a **guess**: mapping 1.14 onto ρ = 1.50 needs hazard ∝ distance^3.2.

```causes
causes:
- {id: C1, mechanism: "Eq. 8 weights state residuals by the gradient of mean teacher-forced token loss over 2K tokens; the score is lost through a per-trajectory stopping hazard (answer stated, then loop to cap). Plan and codec multiply that hazard independently: cap = exp(-H0*rho_plan*kappa_codec)", predicts: "rho(HX1017:DB7) codec-invariant: MATH 1.50 from nearest caps predicts DB7+quad cap 29.6% (obs 28.71%); Zebra 1.325 predicts 20.5% (obs 17.49%); DeepScaleR empty-history exit hazard ratio 0.1269/0.0909=1.40 (E-0169 p4, E-0173 p4)", rival_predicts: "rho tracks whole-plan replay distance ratio (~1.14) and changes with codec", refuted_by: "E-0176 fp32-state x K3 not lowering cap share vs DB7 state; or E-0175 Weyl/SR caps at HX1017 vs DB7 missing exp(ln c/1.50) by >3 pp", share: "caps = 73%/87% of HX1017+quad residual error (measured); ~100% of HX1017-DB7 gap under nearest (measured); 134%/34% under quad (derived)"}
- {id: C2, mechanism: "Eq. 8 prices each head with all other heads clean; errors written in layers 10-17 perturb inputs of narrow, scale-feedback-amplifying heads in layers 16-22, so a head's cost depends on downstream widths and isolated prices rank DB7 below HX1017-type plans", predicts: "whole-plan replay DB7/HX1017-type ratio 1.14 (6.242e-3/5.496e-3, E-0155 p1, HG7 proxy) falls to <=1.0 when layers 18-23 replay at fp32", rival_predicts: "C1: replay ratio unaffected by which layers are clean; hazard not set by replay distance", refuted_by: "downstream-clean replay ratio staying >=1.1, or summed isolated single-head replay costs already ranking HX1017 first", share: "direction of the reversal; magnitude guess (needs hazard ~ distance^3.2)"}
```

Needs the user: C1's natural remedy prices widths by the gradient of the stop-thinking log-odds on generic reasoning traces. That is benchmark-free, but it uses non-termination as a price, which G-106 holds back until the causal restore (E-0176) reports. The line to lift is goal_card "establish causally … before non-termination is used as a score or price". The cheapest check is reading E-0176's fp32-state × K3 cap share once it lands.
