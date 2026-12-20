# PI vs Codex (blind), G-112 termination-targeted cost, 12-20 17:3x
Agree: caps are the dominant channel (E-0177 finished acc |d| <= 1.2 in all MATH contrasts; E-0176 state restore 0.91-0.95 of cap gap);
DP is exact for an additive cost, the heuristic is the cost (Eq. 8); a termination cost is worth testing, benchmark-free, and must first
order the MEASURED cap rates of existing equal-byte plans better than Eq. 8 (incl. >= 1 pair where they disagree) before any DP.
Main risk (both): a fixed-history statistic misses early drift that removes the closing context (E-0176 restore was whole path).
Codex adds: only 287/583 DB7 MATH caps carry a repeated 64-gram (rest may be slow valid reasoning); E-0073: a one-position closing
score ranked cap rates poorly while full-trace replay token loss did better; E-0174 batch noise ~1e-5 ~ single-exchange signal.
Design differences: PI = loop-copy mass + close suppression, one noise injection per head scaled by Delta^2/(12(1-a^2)); Codex =
c_h(b) = sum_t m_t <grad_s log(1-p_close), s^(b)-s^(ref)> under actual quad/PW replay, open-think positions every 128 tokens,
24 non-benchmark traces, <= 8 GPU-h. Taken: Codex's estimator (uses the real codec states, no noise model) + PI's loop-mass term as a
second readout; one gate = cap-rate ordering of existing plans.
