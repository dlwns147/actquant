# Request (user, 12-18 01:3x, verbatim)
"스칼라 모델링을 하는데 스칼라가 아닌 모델링을 하면 수학적인 이점이 있나? 프로세스 밟아봐 관련 수학적 모델링을 고려해서"
(= "We model with scalars; would non-scalar modeling give a mathematical advantage? Go through the process, considering the
related mathematical modeling.")

# Where the current models are scalar (facts)
- Allocation: one scalar price per (head, width) summed additively in a DP (Eq. 8 adjoint; lht1 C_T; 2612.12939 c(tau,W)^2 x Fisher);
  cak1 (valid) says C = unit costs + cross terms + rho; ranking certified only for KV 3-4 / state 6-8 bit.
- Error model: per-token rounding error treated as independent injections xi_s (lht1), lifetime summarized by one scalar tau per
  head (gate-only in 2612.12939 / STEPQuant); sensitivity a scalar f_h or per-layer s_l (note 1218-gradfree: head-dependent scalar
  scales are underidentified and can rerank).
- Measured against those: E-0139 p1: exact codec replay prices are 130-270x smaller than one-step (independent-injection) prices;
  top-20% heads change 28-33% within layers 6-11; note 1218-overwrite: coherent reference rounding alone can create any gap, and
  a 3-bit GGA+PW pair can keep a readable difference after a full overwrite + PW turnover (constructed).
- The GDN transition is a matrix: S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T; erasure acts only along the written key;
  the error is a d_k x d_v matrix; reads are q_t^T S_t. arXiv:2609.30950 uses a forward observability Gramian (matrix) per channel.
- p73: placement across layers 10-17 gives +17.9±2.2 at equal bytes; K3 KV shrinks layer 0-11 state costs to x0.15-0.30.
- User constraints: state-only first; no stride 1; no 2-bit base; no head groups in state costs/plans; derivation before knob
  probes; minimal justified long measurements; target length not fixed; look beyond quantization (G-77).

# Decision it serves
Whether D1's mathematical model of state quantization cost (deliverable: math) should move from per-head scalar prices to a
matrix / operator / covariance model, and what concrete advantage (ranking guarantee, closed form, better allocation, a new
allocation dimension) that buys.
