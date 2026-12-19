# Question (the user, verbatim)
"숫자하나로만 매기는게 문제인가? 뭐 벡터로 재면 더 나아지나?"
(Is giving only one number the problem? Would it get better if we measured with a vector?)
Context: the PI had just explained that GGA's Eq. 8 gives each head and width one number of damage and that the DP
adds these numbers, and that two suspected weaknesses are the short calibration (2K tokens) and the plain sum.
Decision it serves: none now. The idea-cycle trial E-0168 is being scored and nothing about it changes; the answer may be
cited as a user question by the next idea or plan step.

Facts, with files:
- results/E-0155_p2.md: 21 locked 7 MB state plans, 210 pairs. Whole-plan replay distance (the real model run with every
  head quantized together, so cross-head and over-time effects are inside) orders accuracy with Spearman 0.715
  [0.536, 0.895]; Eq. 8 2K 0.638; paired difference +0.077 [-0.146, +0.357]: undecided. Of 12 listed large misorders replay has
  11 right, Eq. 8 3. Split-half reliability of replay 0.993.
- results/E-0154_p1.md: live readout cost C_w 0.681, per-head scalar.
- results/observations.md: E-0075 (cross-time covariance + bias added to the gradient cost: other allocation, no better
  held-out loss prediction); E-0128 p3g (pairwise cross terms: KV x state about 0, same-layer state x state +7..+30 %, the
  cross-term DP picks measured worse on JSD); p3b (additive unit costs order 34 front plans at 0.998 against JSD); p24b (whole
  plan JSD is 0.14-0.68 of the sum, order kept).
- E-0168 (running): arm B1 chooses by whole-plan replay, so it carries all interactions; no accuracy is known.
Please separate: (a) a vector of error kept per head and summed before squaring; (b) pairwise cross terms; (c) several
criteria side by side (a Pareto front); (d) one number from a whole-plan run.
