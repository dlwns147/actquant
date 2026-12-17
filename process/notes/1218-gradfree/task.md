# Can the long-horizon state price be approximated WITHOUT a full-model backward, as PTQ methods do?
User (12-18 00:1x, verbatim): "gradient 를 직접 안구하고 근사할수도 있나? ptq방법들처럼"
Decision it serves: which pricing the value-gated candidates (K1 length-resolved adjoint, K2 cap-probability adjoint,
scouts/261217-2304-req-h15F) should use, or whether a forward-only proxy replaces both.
PI sketch to analyse (not a conclusion): in lht1 (file here) G_{t,s} = J_t^T (u_t-read) Phi(t,s): downstream Jacobian /
Fisher at read t, the read vector, and the GDN transition product. PTQ analogues: GPTQ/OBQ use a local Hessian X X^T of the
layer input (forward-only), HAWQ/SqueezeLLM use Fisher diagonals or Hessian traces, AWQ uses activation magnitudes.
Candidate forward-only proxy: local read-reconstruction cost  sum_s sum_{t>s} || u_t^T Phi(t,s) xi_s ||^2  (all heads at once
from recorded a_t, b_t, k_t, u_t over a long trace; no backward), times a per-head downstream scale F_h (stationary in t)
from ONE short backward or from output-norm statistics.
Facts: p29 (Eq. 8 adjoint costs correlate 0.93 with gate memory; JSD costs 0.85), p73 (layer placement 10-17 decides +17.9
points; KV noise changes early-layer costs x0.15-0.30, i.e. downstream sensitivity is condition-dependent), p76 (192 measured
long-trace 2-bit head costs, layers 0-5).
Questions: 1. Write the exact price and the proxy; which factor does each PTQ-style approximation drop or freeze (downstream
Jacobian over time, cross-time correlation, error direction vs read direction, KV condition)? 2. Which of these can change
the HEAD RANKING between layers (the decision that failed), and which only scales? 3. What already-measured facts bound the
error of the stationary-F_h assumption; what single check (on existing data if possible) decides it? 4. Cost of each route.
