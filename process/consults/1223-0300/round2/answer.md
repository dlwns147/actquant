**Run the four-cell experiment first, with budget competitiveness as the primary question and interaction as a secondary diagnostic.** I withdraw my ±2-point equivalence proposal.

## Final ordered plan

1. **Finish the running state experiment.** Keep the frozen 3-point rule. Below 3, adopt DB7+RSR. Above 3, develop benchmark-free head costs using accumulated read error under actual RSR writes on independent calibration trajectories. Retain DB7 for the initial factorial so both KV3 results remain reusable.

2. **Run KV2 with exact state and DB7+RSR** (1,268 new generations). Declare 16,384 tokens as the primary capacity budget, consistent with the existing verdict. Report 6,000-token costs separately as a deployment scenario. Compare KV2/exact against KV3/S7 first. If exact wins on observed accuracy, prioritize it at the 116 MB ceiling. If S7 wins by at least 3 points, prioritize compressed state. Otherwise retain both candidates. Report paired intervals. For interaction, use an absolute observed difference-in-differences of 4 points as a trigger for conditional calibration. Below that, proceed provisionally with separate curves. Neither decision establishes equivalence.

3. **Spend the remaining 634 generations on one challenger** (1,902 total). If the frozen rule triggered, test the new S7 allocation at KV3 and require recovery of half the HX–DB7 gap. Otherwise test KV2/S11 against KV2/exact and KV2/S7. This establishes whether a modest state upgrade buys useful accuracy while retaining substantial memory savings. Require at least 2 points over S7 to prioritize that upgrade. These are engineering decisions, with uncertainty reported.

4. **Then reproduce Plane before extensive joint optimization.** Its published result warrants comparison, but full-precision weights, short outputs, recurrent feedback, missing implementation and PACE-4 beating dense make its long-generation advantage uncertain. Compare under identical W4, memory accounting and decoding conditions. Then pursue heterogeneous KV/state allocation against the strongest surviving controls.

## Remaining disagreements

Exact/KV2 seriously threatens the **116 MB application case**, but leaves a substantial state-compression opportunity at 82.5–86.5 MB, where exact/KV2 cannot fit. I would retain the state-only goal. I would also avoid assuming that longer contexts necessarily favor larger states without measuring accuracy returns.

RateQuant strengthens the motivation for quantizer-specific costs while narrowing the novelty claim. Its shared K/V curves leave per-head recurrent distortion under deployed rounding, accumulated feedback and joint heterogeneous allocation open. The strongest contribution would demonstrate that these distinctions actually change the winning allocation on long generated answers.