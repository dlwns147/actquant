## 1. Evidence

At 7 MB, fixed W4, KV3 and RSR, the accuracy ordering contradicts the replay-error ordering.

| State plan | MATH accuracy | Unfinished off-benchmark | Forced KL | Recheck cue shift |
|---|---:|---:|---:|---:|
| HX1017 | 86.4% | 53.0% | .040 | −.25 |
| HG7 | 83.0% | 55.2% | .040 | −.15 |
| DB7 | 69.3% | 67.5% | .042 | +.24 |
| W5S | 62.5% | 69.2% | .028 | .00 |

HX1017 was retained after accuracy measurements. HG7 and W5S have one MATH seed each. These are diagnostic comparisons, with no prospective selection claim (`facts.md:1–12`).

Three interventions narrow the explanation.

- Swapping the conditional continuation distribution \(r\) transfers 12.2 [8.8, 15.9] points of the 13.5-point HX1017–DB7 closing gap. Swapping closing probability \(h\) transfers 1.2 [−1.0, 3.6].
- Recheck cue mass transfers only 4.0 [1.4, 6.8] of 11.2 points. W5S has ordinary cue frequency and repetition despite its high failure rate.
- Renewed state error produces a persistent signed shift. Reversing HX1017’s stored error reverses its cue shift. Restoring layers 11/12/14 removes DB7’s shift but strengthens HX1017’s (`facts.md:14–19`).

**Published evidence.** Huang et al.’s [GGA, §4.2.2, Eqs. 7–8](https://arxiv.org/pdf/2610.39931#page=6) weights squared snapshot residuals by squared future-loss gradients, discarding direction. Qin and Shao [reproduce excessive reasoning by suppressing stalled updates in FP32](https://arxiv.org/abs/2612.29580), identifying lost decay in slow Gated DeltaNet heads across their hybrid-model study. Weng et al. [report Qwen3.5-9B accuracy falling from 85.6% to 70.8%](https://arxiv.org/abs/2611.12127) under BF16 nearest rounding at 32K. Neither result establishes that low-bit RSR plans differ through the same failure.

Lotfi et al. [reduce reasoning length by 12–23% through marker penalties](https://arxiv.org/abs/2606.00206) across five weight-quantized models. Our cue intervention and W5S limit that explanation here.

## 2. Question and gap

**Does renewed quantization error systematically distort the balance between retaining old state and incorporating new information, and does that distortion cause both DB7 and W5S to continue reasoning?**

The original \(h/r\) question is substantially answered for DB7. Sign reversal has been demonstrated for cue odds alone. Neither establishes the state quantity to price (`question.md:3–7`, `facts.md:14–24`).

If directional retention error causes both failures, width selection should preserve the effective recurrent transition. If equal-energy errors irrespective of direction produce the same failures, pursue accumulated uncertainty. If the plans respond differently, reject a common retention-based price.

The practical gap is **17.1 MATH points between DB7 and HX1017**, and 3.4 between HG7 and HX1017. Published GGA+PW’s forced pivots already explain much of its original deficit (`tried.md:56`). Freeze that correction and the existing codec throughout.

The remaining attainable gain over HX1017 is unknown. Its deficit to exact state is 2.8 points on the 634-item panel, while it beats exact state by 8.0 on MATH. Exact state supplies no general accuracy ceiling. The cheapest demonstrated causal scorer resolves roughly ±3–4 closing points, insufficient to establish improvement over HG7 (`facts.md:6–15`).

## 3. Hypothesis and decisive measurement

**Hypothesis.** Systematically retaining information that the current update should erase makes the model repeatedly reconsider already available information. Different heads can express this through different vocabulary. HX1017 benefits from cancellation across layers. W5S can have smaller total error while retaining more obsolete information.

The strongest rival is direction-independent corruption of the newly written information. Both predict renewed error and prolonged reasoning. They disagree about reflecting just the error aligned with intended forgetting.

### Intervention

Use the existing state-injection and two-engine machinery (`facts.md:22`). Keep all widths, RSR draws, KV settings and sampling parameters fixed.

For each head and write, obtain the actual historical matrix \(O\), the unrounded historical update \(U\), and its stored reconstruction \(Q(U)\). Let \(A_t\) be the implemented GDN transition before adding the incoming write. Define

\[
F_t=O-A_tO,\qquad E_t=Q(U)-U,
\qquad
P_t=\frac{\langle E_t,F_t\rangle_F}{\|F_t\|_F^2}F_t .
\]

Set \(P_t=0\) when \(F_t=0\). Positive projection restores information intended for removal. The pure-write queue stays unchanged. GGA’s [Algorithm 1](https://arxiv.org/pdf/2610.39931) specifies the historical-state and queue separation.

Run three diagnostic transitions independently for HX1017, DB7 and W5S.

1. Native storage reconstruction \(U+E_t\).
2. Forgetting-direction reflection \(U+E_t-2P_t\).
3. Control reflection along a random direction orthogonal to \(F_t\), constructed to remove the same projected energy where feasible. Record infeasible cases. Use a fixed random seed independent of the prompt.

Reflection preserves instantaneous Frobenius error exactly. Recompute the update from each arm’s own preceding state. This is an FP32 diagnostic intervention with no deployment claim.

First replay the existing 32 identical 4,096-token texts. Record signed projections, state norms, readout changes, cue and closing logits, entropy and numerical instability. Check whether DB7 and W5S both restore more intended forgetting than HX1017. Replay costs approximately five minutes per 128 rows before instrumentation (`facts.md:12,22`).

Then use the existing 200 off-benchmark prompts × two paired seeds, full 16,384-token cap, with a common native HX1017 closing law and each arm’s continuation law. Report paired prompt-bootstrap intervals for closing, first closing opportunity, lengths, cue frequency, repetition and malformed endings. Verify the native W5S deficit survives fixing \(h\) first. Smoke-test runtime and stay within 64 GPU-hours (`CHARTER.md:87–98,116–137`).

**Prediction and retirement.** Both weak plans should improve more under forgetting reflection than under the matched control, relative to HX1017. Reject the shared cause if either plan shows the opposite signed projection or a resolved opposite causal effect. An interval spanning zero is inconclusive. Recovery fractions for intervention and control are unknown.

This differs from the failed accumulated-error and continuation-value approaches (`tried.md:23–29`) by intervening on a physically specified component of every write at preserved error energy.

**Stop before proposing a width selector.** The existing sign evidence concerns cues, and W5S is precisely the counterexample to extrapolating that result. Establish causal transfer to continuation first.