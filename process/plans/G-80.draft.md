Published rules are now scored on our items. Above 5.8 b/value the full-precision state is not measurably better than
the Eq. 8 DP, so no cost model can show a gain there. At 7 MB the gap is 31 (MATH) and 67 points (ZebraLogic), and the
price used moves accuracy by 23-33 points. The contest belongs there, and it reaches the final score first.

```plan
goal: "G-80"
question: "At 6,998,368 B, does protecting the heads whose quantized state norm drifts away in long decoding give more correct answers than the Eq. 8 DP, and more than the same number of width changes chosen by live readout error?"
theory: "Eq. 8 prices a rounding error at the full-precision trajectory. In five 2-bit heads the scale is re-fitted from the quantized state itself, so error feeds the next step size and the norm runs away (experiments/E-0157, E-0158). Eq. 8 cannot see this. Missing: whether it costs answers; the gated norm after the readout may remove it."
method: "none"
baseline: "Eq. 8 DP P52DB7 at 6,998,368 B: 44.58 % MATH, 22.92 % ZebraLogic, 120 items x 4 seeds each (experiments/E-0156/results/p123_summary.md). The GGA+PW rule at this size is not run on these items: S1 runs it. STEP+PW and PACE-4/8 at their own sizes lose 7-20 points to the same DP."
measures: "Correct answers of free generation to 16,384 tokens on MATH and ZebraLogic, cap hit = wrong, paired by item and seed, W4 + K3, equal bytes. Simultaneous item-clustered intervals. The cost never sees accuracy. confirmed: accuracy is the verdict only (G-89)"
prediction: "The drift-screened DB7 beats P52DB7 and its live-error control. Against it: over 20 stored plans the width of layer 22 head 16 does not follow accuracy, so a tie is the more likely outcome by the records"
steps:
- {id: S1, kind: "first_test", does: "Score the stored plans of E-0157 on the locked E-0156 items: screened DB7 (a), its live-error control (b), screened HX1017 (c), its control (d), frozen HX1017, and the GGA+PW rule at 6,998,368 B; P52DB7 and fp32 are there already. 4 seeds, both tasks; seeds 4-7 only for a comparison whose interval still contains both 0 and +4.", advances: "test", branches: ["a beats P52DB7 and b with simultaneous lower bounds above 0 on at least one task and no loss on the other (resolution about 5-8 points at 4 seeds; room 31 and 67) -> S2", "a does not beat P52DB7 or b does as well: drift is not what costs answers -> S3"], cost: "<=32 GPU-h / 2 calls"}
- {id: S2, kind: "derivation", does: "Derive the cost of scale feedback under PW-S8 from widths and clean-run statistics, so that the screen becomes a price inside the DP rather than a list of heads, with a frozen prediction for 6 and 8 MB.", advances: "prediction", branches: ["A price that picks other widths than Eq. 8 at 6 or 8 MB -> replan", "It reduces to a known rule or picks the same widths -> replan"], cost: "0 GPU-h / 3 calls"}
- {id: S3, kind: "first_test", does: "Stage A of the kept-response candidate (scouts/261219-0458-IP4E/regate_K4_claude.md): does it choose other widths than Eq. 8 at 6,998,368 B, and if so score that plan on the same items.", advances: "test", branches: ["It beats P52DB7 with a simultaneous lower bound above 0 -> replan", "Same widths, tie or loss -> replan"], cost: "<=16 GPU-h / 2 calls"}
caps: {scouts: 0, derivations: 1}
running: "nothing; E-0156 seeds 4-7 at 5.79 and 6.44 b are not worth running: neither point has room above the DP"
failed_before: ["Four derivations without a design (knowledge/derivations.jsonl)", "Whole-plan replay and live readout error did not order plans better than Eq. 8 (experiments/E-0155, E-0154)", "Horizon-weighted and 16K Eq. 8 lost 8.75 and 18.75 points (experiments/E-0138/report.md)"]
against: ["Plan a differs from P52DB7 in 36 heads and costs 3.1 x more by Eq. 8, so a loss could come from the donors and not from the drift account", "Bytes are formulas and nothing is packed: PACE ran with fp32 scales but was priced at fp16 (+0.5 b/value if kept), and STEP rounding differs from its repository on under 1 % of head-states (process/readings/E-0156-p3/reading.md). The PACE gap favours PACE, which still lost; the S1 arms all share one codec, so their byte ranking does not depend on it", "HX1017 was picked from many plans on MATH dev items and may fall back on these items"]
alternative: "Finish retrieval and measured peak of the published methods first. Later: the methods at their own sizes lose by 7-20 points, so those numbers cannot change which rival the 7 MB contest must beat."
answer: "none"
```
