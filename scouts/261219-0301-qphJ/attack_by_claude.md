## K2

**1. Cause.** One rival cause makes every WIN clause fire: late-position weighting of the direct codec effect, with no token feedback involved.

- K is identified from random token substitutions, and it is strictly causal. Any perturbation, including a substituted token, spreads to all later 128-token blocks. E-0154 gate (observations line 6): a rounding-size change to one 16-token chunk moves the cost from 2.18 to 4.14, and exact repeats are bitwise identical. Project memory p74 also records "replay = chaos not bug".
- So the estimated K is roughly a lower-triangular smoothing operator, the same for every head. R = I + K + … + K^(H−1) then acts as a cumulative-sum weight on the later probe coordinates. The candidate's own witness has this form: K₂₁ = .5 moves weight onto coordinate 2.
- Concrete case: the K-scored plan moves precision toward heads whose direct error appears late in the trace. E-0142 p1 (areas.md) measured that keeping precision only after token 4,096 recovered 29.9 points.
- Clause values in that case: challenger 59 %, Eq. 8-DP 46.7 %, P69HG7 53.5 %, K=0 scorer 50 %. Bytes and peak are equal, and the guardrails pass. The +5 lower bound against every comparator fires.
- The cause is a horizon weight on d, not a returned token disturbance. The K=0 arm does not separate the two, because it opens the return and drops the late weighting at once. The candidate's secondary clamped-token read could tell them apart, but it sits outside WIN.

**2. Method.** There are two problems: a resolution limit nobody priced, and an omitted baseline.

- **Single swaps are below the noise floor.** The certificate works through one 3↔4-bit swap of two same-shape heads. E-0117 (observations line 21) measured one state head moved from fp32 to int8 at a per-token KL of 4e-7. That is far below the bf16 batch-shape noise of 0.44–0.50 nats per 512 tokens (same line; project memory "bf16 NLL noise ~0.5 nat/512 tok"). A 3↔4-bit swap is larger than fp32→int8, but the candidate gives no evidence that it clears this floor. The 64-prefix screen already spends .0245 of a .025 margin on sampling error alone (candidate's poc). The likely outcome is no sign-resolved swap. The 8 GPU-h screen then ends as a feasibility result, and the incumbent Eq. 8-DP is kept by default.
- **Omitted recipe: the PACE head ranking** (frontier row 2, arXiv:2610.29545 §3.2). Retained error is e_h/(1 − a_h^{2dP}), computed from gates alone. It needs no backprop, no token injection and no K table. Applied to the same GGA+PW codec and the same 7 MB DP, it is an eligible matched-cost comparator. The charter names PACE among the published state methods to beat, but the candidate leaves it out.
- **Outcome that selects it:** a PACE-ranked plan lands within 5 points of the challenger (a practical tie). By the candidate's own tie rule, the lower charged cost wins, so PACE is chosen. That retires the K model's build cost: the 2.36 M head-token codec updates plus the injection runs.
- I could not check from the records whether the project has run a PACE-ranked 7 MB plan, so that contrast has no measured value.
