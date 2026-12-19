# Why GGA+PW loses at 4.45 bits

No `before.md` or `result.md` is present. The latest contradiction comes from E-0165. The kept-response remedy assumed that improving an isolated head exchange would improve the complete plan. On untouched traces, its HX1017 exchange improved its own score by 0.0027, with lower bound 0.0007. Whole-plan replay instead **worsened by 31 × 10⁻⁶**, with a gain interval of [−70, +7] × 10⁻⁶. The predicted sign missed, although the reversal remains unresolved. The scores have different units.

E-0166–0167 also undermine the first-power remedy. At 6→8 bits, own-rounding log error fell by 1.39 per bit, twice the predicted 0.69. The width-independent queue error flattened the full-codec curve.

## What fails first

I verified the 12 E-0136 seed-0 score pairs. G7 exhausted 16,384 tokens on every case. A7 finished correctly in 2,969–14,979 tokens. The generation files are absent locally, so the first divergent reasoning step is unknown.

On the separate K3 archive, G7 versus DB7 loses 23.75 percentage points on 480 matched cells. Excess cap hits contribute 25.00 points, offset by 1.25 points fewer finished mistakes. The historical bf16-KV comparison has no loss on the 20 short items. At 5.79 bits the DB7 deficit against FP32 shrinks to 1.25 points on both tasks.

The near-zero association with 2-bit head count (−0.057), K3-on/off replay agreement (0.997), and persistence of 10/12 live-score errors after removing dominant positions weaken explanations based on head count alone, KV interference or isolated calibration spikes.

## C1. Errors from different heads reinforce or cancel downstream

GGA prices each write independently. Its two-stage rule reserves 32 FP16 pivots at this budget. DB7 reserves none. The resulting allocation changes which errors arrive together at subsequent layers.

Two individually small errors can push the same downstream decision in the same direction. Conversely, a costly isolated error can cancel another. Summing squared individual effects discards both possibilities. The allocator can therefore protect a pivot while leaving several jointly damaging heads exposed. Forced whole-plan replay retains these interactions.

**Prediction.** On fresh non-benchmark traces, replay the HX0 and HX1017 changes separately against their common H7 parent, then jointly across head subsets within each change. Measure the difference between complete-plan output distance and the sum of isolated output distances. I predict the interaction residual favors HX1017 by **at least 0.000342**, half its archived replay advantage of 0.000683. The half-share is a guess. A stopping-specific explanation permits negligible residual. A held-out decomposition whose upper bound falls below 0.000342 refutes this forecast.

This explains the HX0/HX1017 reversal (23.33 points), HG7/HX0 (21.04), and HX1017/P138B (17.92). It leaves P52DGB7/HX0 unexplained, where even K3 replay fails.

**Share.** Replay reduces large-gap ordering errors from 18 to 9 of 109, a derived 50% net reduction. Attribution to interactions remains conjectural. The measured 23.75-point G7–DB7 allocation gain establishes room for this mechanism, without isolating it.

## C2. Quantization weakens the transition from checking to finishing

GGA averages sensitivity over reference tokens. A small error specifically when the model has enough information to finish can have little average cost. If it reduces the probability of leaving the checking sequence, another round of checking exposes the state to further rounding. Repeated missed exits consume the generation budget even after a correct conclusion.

E-0153 p5 found that correct conclusions appeared around token 3,253 in the relevant capped rows, leaving approximately 13,131 tokens. Among rows with repeats, 65.3% first repeated after stating the answer. This temporal ordering supports the mechanism, although stating a correct value does not establish readiness to stop.

**Prediction.** On fresh G7/DB7 matched MATH generations, I predict approximately **10.25 points** of excess G7 caps contain an unboxed correct conclusion, from the measured 25-point cap gap multiplied by the pooled broad-minus-strict detector share, 0.482 − 0.072. C1 alone requires no such concentration. Refute the forecast if the held-out interval excludes 10.25 points. Refute the mechanism more directly if matched-prefix replay shows no reduction in G7’s probability of entering final-answer mode after those conclusions.

This fits the cap pattern on algebra/1238, algebra/1274 and probability/223, although their missing text prevents individual attribution. It leaves searches that never reach the answer and the specific head allocation responsible unexplained.

**Share.** The projected 10.25 points equal 43% of the 23.75-point deficit **(guess)**. The two causes can overlap.

```causes
causes:
- {id: C1, mechanism: "Independent write prices omit reinforcement and cancellation between heads.", predicts: "HX1017 interaction advantage ≥0.000342, half E-0155 replay gap", rival_predicts: "Near-zero interaction residual is sufficient", refuted_by: "Held-out joint-minus-isolated replay upper bound below 0.000342", share: "50% net large-gap ordering error reduction under replay (derived), causal attribution unknown"}
- {id: C2, mechanism: "State errors suppress transitions from checking to finishing after a correct conclusion.", predicts: "10.25 pp excess unboxed-correct caps, E-0153 p2 and p5", rival_predicts: "No selective loss of exit probability after conclusions", refuted_by: "Held-out cap decomposition excludes forecast or matched-prefix exit probability is preserved", share: "43% of G7–DB7 MATH deficit (guess)"}
```