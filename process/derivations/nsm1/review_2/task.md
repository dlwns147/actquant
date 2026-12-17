# Derivation nsm1: non-scalar (matrix / operator) model of recurrent-state quantization cost (D1, deliverable: math)
User G-78: "스칼라 모델링을 하는데 스칼라가 아닌 모델링을 하면 수학적인 이점이 있나? 프로세스 밟아봐 관련 수학적 모델링을 고려해서"
Value gate (batch scouts/261218-0115-req-yYwk, both candidates valuable; gate files here): K1 = "GDN state allocation by
future-observable key rank" (Codex: PARK strong / Claude: PARK moderate), K2 = "matrix covariance / Lyapunov model with
direction-resolved lifetimes, temporally correlated rounding and transform-coded allocation" (PI; REJECT strong cannot-fail /
REJECT moderate strawman-rival). Proof plans = the gates' design lines (gate_codex.md, gate_claude.md), notably: the one-cut
identity with correct post-store read indices, the weighted low-rank optimum, the exact repeated-store recursion
E_j = P_j A_j E_{j-1} + (P_j - I) S_j + eps_j, and for K2 the second-moment recursion under A_t = a_t (I - b_t k_t k_t^T), its
stationary (Lyapunov) form, coherent vs independent injection scaling, reverse water-filling gain over the scalar optimum.
Decision it serves: whether the D1 math model of state quantization cost must be matrix-valued (and what it changes: a
certified exchange, a closed form, a new allocation axis), or the per-head scalar price suffices (state the bound under which
the scalar choice is certified). Facts: E-0138 p1 (RETIRE: 16K adjoint scalar prices gave worse plans, -18.75; layers 0-5
under-priced ~30x vs 2K), E-0139 p1 (exact replay price 130-270x below one-step independent injection), note_overwrite
(coherent reinjection explains any gap; survival after turnover reachable), lht1 (scope: not layers 0-6 under K3, not
saturated 2-3 bit heads).
