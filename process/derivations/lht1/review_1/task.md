# Derivation lht1 — long-horizon cost of per-token state rounding in a gated-delta-rule (GDN) head
User (12-17 23:3x): "왤케 계속 실험적으로 뭔가를 파악하려 하는거 같지? 그래서 이거바꿔서 조금하고 저거바꿔서 조금하는 경우가 굉장히 많음"
(after G-61 "head 단위로 안된 이유를 분석해야지", G-68 "오차가 얼마나 남는지 못해? 아니면 다른 score 를 제안을 하든가", G-69
"근거를 가지고 ... 최소한으로"). Component: D1 (deliverable: math). Earlier: cak1 (valid; C = unit costs + cross terms + rho,
ranking certified for state 6-8 bit) - it did not model the generation horizon.
Question: derive, from the GDN recurrence S_{t+1} = a_t (I - b_t k_t k_t^T) S_t + b_t k_t v_t^T and the deployed codec
(per-token GGA rounding of the persistent part O with an 8-entry FP8 queue of recent writes, PW), the expected output
divergence (KL / JSD to second order, Fisher-weighted) accumulated over a generation of length T caused by quantizing head h
at width w, with every other head exact. Then:
 (i) a closed-form or one-forward-pass computable score C_T(h, w) (e.g. injection variance x a lifetime / adjoint factor),
     with its assumptions named (A1..An: independence of rounding errors across tokens, stationarity, small-error
     linearization, attention/KV downstream treated as fixed, ...);
 (ii) how C_T depends on T: when does the ranking of heads at horizon T0 (short window) agree with T (16K)? Give the
     condition in terms of head lifetimes, and so the minimal calibration length T* for a target rank agreement;
 (iii) what the short-window forward JSD (512 scored tokens after a 1536 prefill, error injected at chunk boundaries)
     estimates under the model, and why it misranks heads whose lifetime exceeds the window (facts: p71/p72/p76);
 (iv) what the Eq. 8 writeback-adjoint gradient cost on 2048-token windows estimates under the model (fact p29: Spearman
     0.93 with gate memory length) and where it departs from C_T at T = 16K;
 (v) the interaction with KV quantization noise downstream (fact p73: with K3 on, early-layer state costs shrink x0.15-0.30)
     at least as a stated term or assumption; and with multiple quantized heads (cak1 cross terms).
Decision it serves: replace the trial-and-error pricing (p64-p79) by one derived score and one decisive test. Obligations
(assumptions to check by measurement) must be listed so a single probe can resolve them.
