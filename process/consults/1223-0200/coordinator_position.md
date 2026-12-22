# Coordinator's position, written before Codex was asked (2026-12-23)
1. The state plan in use (HX1017) is accuracy-informed, so the state mixed-precision METHOD of D1 is still missing; RSR is a codec gain on top of it. First ask how much the plan matters once rounding is read-shaped:
   2 x 2 on the 634 items, plan {HX1017, DB7 (Eq. 8 DP, benchmark-free)} x rounding {quad, quad + RSR}; two new arms (DB7 + quad, DB7 + RSR), ~5.5 GPU-h.
   RSR closes the plan gap -> take the benchmark-free plan + RSR as the state method and go to the joint plan. Gap stays -> derive the width cost under RSR.
2. Width cost under RSR: per head and width, the read-weighted error that RSR leaves, measured closed loop over thousands of tokens (early error misorders), DP over bytes. Not a KL-swap screen.
3. The joint plan starts as soon as 1 is answered: the KV side is K3 g128 everywhere now; 7 MB of state is small beside KV at 16K tokens, so the joint gain may be larger than more state work.
4. Beside it: shrink the 3.5 MB shared table; LeapQuant / STEP / PACE at 7 MB; second model with settings frozen. Needed for the claim, not for the direction.
