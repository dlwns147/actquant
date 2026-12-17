# User request (G-79, 2026-12-18, verbatim)
"최신 최선 연구를 바탕으로 KV/state (혹은 joint) mixed precision quantization 의 research gap 을 분석하고 수학적 모델을 제안하는 프로세스 진행해봐"
(follow-up: "이런게 없었나?" — has this been done before?)

Translation: Based on the latest and best research, analyze the research gap of KV / state (or joint) mixed-precision
quantization and propose a mathematical model.

## What already exists in our records (do not re-propose; say what yours adds over each)
- cak1 (knowledge/derivations.jsonl, VALID): plan cost = sum of unit costs + cross terms + rho; ranking certified for KV 3-4 /
  state 6-8 bit; open: eps_safe (low-bit state ranking scope), KV side of A5, KV:state scale.
- lht1 (long-horizon state cost; adjoint / Lyapunov pricing): E-0138 p1 RETIRED its plans (B -8.75, C -18.75 vs 2K Eq. 8 A 46.67, MATH dev).
- nsm1 (matrix / covariance state cost, G-78): proof valid, predictive not ready (needs exact replay; cross-layer exchanges
  need whole-plan JSD; width-invariant reinjection length failed held-out 0.0037 vs 0.0075); A7 cross-term check E-0139 p2 running.
- E-0139 p1: exact GGA+PW replay prices are 0.4-0.7% of one-step rounding prices (re-rounding a gridded state injects little).
- E-0141: a fixed key basis + 4-entry ring of recent off-subspace writes REJECTED vs equal-byte static rank (slow heads want permanent rank).
- E-0108 grid (Qwen3.5-4B W4, MATH 400, 32K): best static cell changes with output length (K3S5 below 8K, R = KV4 + fp32 state at 8-16K).
- p62 joint KV+state one-currency DP ties incumbents (72 MB -1.4, 82 +1.8, 93 +1.1, 8 seeds). Best state-only evidence: Eq. 8
  gradient-cost state DP beats the GGA+PW rule at 7-9 MB.
- Earlier request batches on this line (all state-only, G-65): scouts/261217-2304-req-h15F, 261217-2354-req-KSlo,
  261218-0011-req-Hmqn, 261218-0115-req-yYwk; scout batch 261218-0109-ChTN.

## Decision it serves
D1 (CHARTER §1): which mathematical model of KV / state / joint mixed-precision cost to adopt for the ONE joint KV x state
plan whose best KV:state split moves with memory and output length (D-126), and the first test that would decide it.
Frontier file is dated 2026-12-09: search for newer work (through 2026-12-18) before naming gaps.
