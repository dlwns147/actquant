## Evidence

The failed joint design loses **before memory pressure**. On 410 hard items at 60.2 MB, starting with 8-bit PW and switching to HX1017 gives 34.1% natural accuracy against 42.0% with HX1017 throughout. At 5,760 cached tokens, before either changes precision, the deficit is already 5.9 points [2.0, 9.8]. All 121 answers completed by both are correct (`question.md:228`).

Yet a wider initial state helps E32 by 5.4 points [2.5, 8.2] (`question.md:229`). The value of extra storage depends on the destination codec.

The strongest evidence for why comes from replacing components of the fitted recurrence. Transplanting HX1017's retention into DB7's compensated mean law raises natural accuracy from 68.9% to 83.0%, against 84.4% for HX1017's entire compensated law. Replacing only the update gives 70.2% (`question.md:168`). However, a reverse transplant into the real codec failed to reproduce the predicted harm (`question.md:173`).

Shin's [joint quantization study, abstract](https://arxiv.org/pdf/2611.38968) reports Qwen3.5-4B GSM8K accuracy of 0.555 with 4-bit KV and 6-bit state with error feedback. Li et al.'s [Preserving Updates, abstract](https://arxiv.org/pdf/2610.15709) identifies coherent rounding errors and intervenes through buffered updates and directional rounding. Neither result establishes that preserving the original recurrence is optimal for long natural generation.

## Question and gap

**Can surplus state bytes suppress rounding noise while preserving the beneficial forgetting of the eventual small codec?**

If yes, use surplus memory for a more accurate implementation of one recurrence throughout generation. If no, abandon this justification for spending slack on state and prioritize KV.

The closed quantity is the assignment of widths to heads and blocks. The open quantity is **the recurrence implemented at each precision**. Codec changes are expressly permitted (`CHARTER.md:25–26`).

The measurable opportunity is 7.8 points of failed-design recovery. The gain beyond the incumbent is unknown. The noise-free compensated law beats its corresponding real codec by 3.5 points [1.4, 5.5] on 634 items (`question.md:163`), an informative reference, not an upper bound for the hard panel. The hard-panel comparison has approximately ±3.9 points uncertainty (`question.md:228`). A worthwhile improvement beyond recovery could therefore escape this first test.

## Hypothesis

**Cause.** The wide prefix implements the wrong effective recurrence. Borrow [bumpless controller transfer, tracking-mode description and simulation](https://www.mathworks.com/help/simulink/slref/bumpless-control-transfer-between-manual-and-pid-control.html). The incoming controller tracks the outgoing controller's behavior before taking control. Here, make the wide representation track the eventual narrow representation's mean dynamics from the first write, avoiding a change in the model's effective memory when storage shrinks.

The strongest rival is that correlated rounding residuals themselves induce useful behavior. Matching mean retention would then fail even if the measured coefficients match. The real-codec counterexample makes this credible (`question.md:173`).

## Idea — Preserve the recurrence across precision changes

**Score and calibration.** On 32 disjoint 2,048-token WikiText windows, collect per-head old state \(S\), native decayed old contribution \(X\), native update \(U\), and decoded post-write state \(Y\), including PW feedback. Run compensated HX1017 and 8-bit PW separately. Fit each codec's effective coefficients by pooled least squares,

\[
(a_h,b_h)=\arg\min_{a,b}\sum_t\|Y_{ht}-aX_{ht}-bU_{ht}\|_F^2.
\]

Use HX1017's fitted coefficients as the target. For the wide codec replace its pre-encoding write by \(p_hX+q_hU\). Score the resulting measured recurrence by

\[
D(p,q)=\max_h
\frac{\|(\hat a_h-a_h^*)X_h+
(\hat b_h-b_h^*)U_h\|_F}
{\|a_h^*X_h+b_h^*U_h\|_F}.
\]

Stack calibration tokens in each norm. This measures recurrence mismatch without answer labels or termination signals.

**Search.** Initialize \(p=q=1\). Replay complete windows, refit the wide coefficients, and update \(p_h\gets p_ha_h^*/\hat a_h,\ q_h\gets q_hb_h^*/\hat b_h\). Evaluate initialization and two complete updates. Freeze the lowest-\(D\) iterate, rejecting nonfinite or negative gains. Check transfer on 16 independent windows.

**Joint decision.** Start KV at four bits and state at corrected eight-bit PW. Before allocating each 128-token block, retain the wide state while the next block fits. At first overflow, convert once to compensated HX1017, disable the corrections and release approximately 7.6 MB. Subsequently lower oldest eligible KV blocks one bit at a time to two bits until each allocation fits. Include queue conversion and scratch in measured peak (`facts.md:3–4`). This fixed schedule isolates the new decision.

**Concrete case.** At the recorded 5,760-token checkpoint, FH has made no precision change and already trails by 5.9 points. The proposed arm has applied the destination recurrence on every prefix write. For the measured DB7-to-HX1017 discrepancy, it targets the retention replacement associated with 83.0%, avoiding the update-only intervention associated with 70.2% (`question.md:168,228`). Actual wide-codec coefficients remain to be measured.

**Cost and test.** Two FP32 constants per head require 6,144 shared bytes. Fold gains into decay and update scalars before the matrix write. No shadow state or extra recurrent pass at deployment. Report packed peak and measured tokens/s. Run paired natural generation on the 410 hard items to 8,192 tokens with matched four-bit starts, comparing corrected wide, ordinary wide, fixed HX1017 and a control using globally pooled gains. At 3,500 tokens/s the four-arm decode ceiling is 1.07 GPU-hours before overhead (`CHARTER.md:30`). Smoke-time calibration and decoding before committing the three-hour budget.

**Forecast and retirement.** Predict recovery in the corrected arm greater than the pooled control. Magnitude and four-bit incumbent accuracy are unknown. Retire if held-out recurrence mismatch falls but the paired accuracy improvement over ordinary wide has a nonpositive upper confidence bound, or pooled gains suffice. Require a separate fresh win over fixed HX1017, strongest static and PM-KVQ at equal measured peak before claiming D1.

The nearest published intervention is [Li et al.'s directional rounding](https://arxiv.org/pdf/2610.15709). It preserves native updates. This proposal deliberately reproduces a different codec's effective recurrence. It extends `tried.md:105` by targeting both coefficients across storage regimes, including deliberate forgetting during the wide prefix.