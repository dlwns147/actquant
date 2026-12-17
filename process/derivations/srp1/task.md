# Derivation srp1: a mixed-precision cost model for the GDN recurrent state that beats the published state modeling (D1, deliverable: math)
User (verbatim): G-80 "단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임";
G-81 "그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고";
G-82 / D-137 "실험에 의존하지 말고 최신 최선 연구의 gap 및 수학적 모델링 프로세스에 집중".

Candidate (value gate, scouts/261217-1851-req-pOCl K5; Claude PARK moderate, Codex REJECT strong on design; both valuable):
"State: re-injection-corrected gradient price (sensitivity x replayed injection, width-dependent) instead of GGA's one-step
gradient-weighted rounding error" (candidate.md). Proof plan = both gates' lines (gate_codex.md K5, gate_claude.md K5), notably:
- keep the systematic (uncentered) injection: for deterministic coherent error e, Cov(e) = 0 while (g^T e)^2 is large;
- do not double count propagation (a replayed injection already contains it; no separate lifetime multiplier on top);
- temporal cross terms stated separately; snapshot strides 16-32 (D-129: no stride 1, no 2-bit base, no head groups);
- the model must be compared, as a prediction, against published GGA+PW (2610.39931), STEP, PACE (2610.29545) and our local
  per-head Eq. 8, and say where each is a special case or where they must differ.

Facts the model must explain or be consistent with (facts/): E-0139 p1 (exact replay price = 0.4-0.7% of one-step; top-20% heads
change 28-33% in layers 6-11); E-0139 p2 (cross terms flip 1/275 same-layer exchange signs; the price must be per-head LAYER-OUTPUT
error; nsm1's state-read price L right on 22/35); E-0142 p1 (fp32 vs carried 7 MB state from 4K: 65.2 vs 35.3; carried state of
layer 22 head 16 at 2 bits is 3,824x the fp32 norm: an instability no variance model predicts); E-0138 p1/p3 (16K adjoint prices
gave worse plans; within-layer reversals); best current evidence: 2K Eq. 8 gradient-cost state DP beats the GGA+PW rule at 7-9 MB.
Latest literature: literature/ (two fresh frontier readers, 2026-12-18, state rows first).
Earlier derivations: earlier/ (cak1 valid; lht1; nsm1 valid / predictive not ready, with reviews).

Decision it serves: the D1 state cost model to adopt; what it predicts that GGA+PW / Eq. 8 do not (which heads, which widths,
including when a low width is unstable), stated before any test; a test only for its obligations (D-137: no experiment to discover).
