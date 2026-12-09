# E-0075 — feasibility check for C-0158 (second-order, loss-weighted state-error model vs GGA's diagonal cost)
kind: feasibility (PARK; no win / kill predictions; not a result on C-0158). Where: gs15, one GPU freed by E-0072
(GPU 2 after E-0072-chain-b2 has its end line) or any idle GPU in --lanes; <= 6 GPU-h.

## What this check measures (development data only: E-0067's BF16 dev traces on GSM8K TRAIN, split A / B by item)
1. Per head and per codec option (RTN / Weyl at 2,4,6,8 b as in GGA@44's menu; PW-S8 queue on / off) on split A:
   the adjoint gradients g_t (GGA's code path), the rounding-error mean E[e] (bias), the error autocovariance over lags
   under each rule, and (if E-0072 has finished) the scale-feedback gain. Score_full = E[(sum_t g_t^T e_t)^2] with
   cross terms; Score_diag = GGA's cost; Score_tau = per-head time-constant rule (E-0067 probe tau).
2. Disputes: at GGA@44's byte budget (4.75 b), solve the allocation under each score; list head x (codec, width)
   exchanges where Score_full and Score_diag (and Score_tau) disagree; count them and their share of heads.
3. Held-out replay on split B: for each disputed exchange, apply it alone on top of GGA@44's allocation and measure the
   change in teacher-forced future loss (whole trace and stop-position-weighted); sign accuracy of each score with
   bootstrap over traces; the within-write vs cross-time share of the predicted difference.
4. Cost; projected GPU-h for a 300-item GSM8K thinking-16K verdict of 3 picks (full, diag = GGA@44, tau).

## Decision after it
A prereg for C-0158 is written only if (a) disputes cover >= 5% of heads and change the locked pick, (b) Score_full's
held-out sign accuracy on disputes exceeds Score_diag's by >= 0.15 with lower 95% > 0 and exceeds Score_tau's, (c) the
predicted gain is not entirely within-write, (d) the verdict fits <= 40 GPU-h.
