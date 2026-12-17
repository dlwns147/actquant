# Request (user, 12-17 23:4x, verbatim)
"2612.12939를 개선하는게 목표가 될수 잇지 않나?"
(= "Couldn't improving arXiv:2612.12939 be the goal?")

# Facts the PI attaches
- arXiv:2612.12939 "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention" (2026-12).
  Method: 2K-window Fisher importance of GDN state channels x analytic memory-length correction c(tau_h, W)^2, tau_h from the
  gate decay. Table 3, Qwen3.5-2B-Base, 50% GDN capacity, RULER-16K: corrected 2K 67.56, raw 2K 63.32, raw 32K 66.98
  (avg retrieval 58.63 / 57.67 / 58.19). Assumptions (§3.3): approximately exponential retention, negligible cross terms,
  stationary decay-adjusted second moments. Endpoint: channel pruning in blocks of 8, retrieval + general LM evals.
- Our setting (CHARTER D1): Qwen3.5-4B, W4 AWQ fixed, GGA+PW state quantization codec (state re-rounded every decode token,
  PW queue of 8 FP8 writes), mixed bit-width per head from menu {2,3,4,6,8}, KV K3; endpoint MATH / ZebraLogic, generation
  cap 16,384; budgets in bits/value (4.45 = 7.00 MB).
- Failure at 4.45 bits (p71): 94-96% of wrong answers are cap hits; plan H7 (head JSD costs) 37.9, DB7 (Eq. 8 2K gradient)
  46.7, HG7 53.5. p73: swapping H7's layers 10-17 for HG7's gives +17.9±2.2; layer 0 swap -5.
- Long-trace JSD orders plans like accuracy (p72 MATH, p76 24 non-bench DeepScaleR traces); WikiText 2K variants do not.
  Separation starts in the 1-2K bin; p79: minimal order-keeping length 2K (MATH) / 4K (DeepScaleR, borderline).
- p29: Eq. 8 gradient (2K WikiText adjoint) Spearman 0.93 with gate memory length (median 28 tokens; 138/768 heads > 512).
- Derivation lht1 (review_1 VALID with scope; files lht1_*.md): C_T = 1/2 E||sum_s G_{t,s} xi_s||^2; one reference forward +
  one adjoint prices all heads x widths; c_T = B_T/(2T) + (M/2)[1 - E min(Lambda,T)/T]; T^2 for T<<tau, T*tau for T>>tau;
  tau depends on error direction, read and downstream, not the gate alone; no universal T*; Eq. 8 = same object truncated
  at 2048 with a diagonal approximation. Not certified for layers 0-6 under K3 on 16K traces, nor heads saturated at 2-3 bits;
  does not imply min JSD = max accuracy.
- Running: E-0138 p1 already includes 2612.12939's correction as arm B (2K Eq. 8 x c(tau,W)^2) against A (2K Eq. 8),
  C (Eq. 8 on 24 16K traces), D (cap-probability prices).
- User constraints: no stride 1; no 2-bit base costs; no head groups in state costs/plans; state-only until a state method
  is settled; derivation before knob probes; minimal, justified long measurements; target output length is not fixed at 16K.

# Decision it serves
Whether D1's state method and paper are framed as an improvement over 2612.12939 (its nearest prior), and what that
improvement is.
