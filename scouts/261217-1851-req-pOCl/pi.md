# PI draft (blind; written before reading codex.md)

## PI
```gaps
gaps:
- title: "Length-dependent rate-distortion model of the joint KV x state budget: non-propagating KV error vs re-injected state error, with a closed-form optimal split b_KV*(T, M), b_S*(T, M)"
  root_question: "Can one rate-distortion model, with KV error that does not compound (each cached token's rounding error is read once per later query through attention weights) and state error that is carried and re-injected by the recurrence, predict how the best KV:state bit split moves with output length T and memory M on Qwen3.5-4B W4, better than any fixed split and than PM-KVQ's length schedule?"
  contribution: "Existing mixed-precision methods price each axis with its own proxy (KIVI / KVmix / MultiAlloc / PM-KVQ on KV; GGA+PW, PACE, STEP on state); the only joint study (2611.38968) fixes KV4 + state6. None says why or how the best split should move with length. A model with a derived split law gives (i) the charter's claim in closed form, (ii) a lookup over (M, T) from a few measured constants instead of a grid, (iii) a falsifiable shape (the sign and slope of d b_KV*/d log T)."
  source_type: "bridge (our observation x a paper's account)"
  source: "E-0108 grid: best static cell changes with length (K3S5 below 8K, KV4 + fp32 state at 8-16K); p62 one-currency DP ties incumbents (no length term); cak1 unit + cross cost (valid, length-free); E-0139 p1: replay price of a gridded state = 0.4-0.7% of one-step (re-rounding is coherent, so state injection is not white); E-0141: slow heads (a > 0.999) dominate late readout; PM-KVQ 2505.18610 (progressive KV precision with length); GGA+PW 2610.39931 (PW keeps recent writes exact)."
  thesis: "D1: joint KV x state plan whose best split moves with memory and output length"
  hypothesis: "Model. Output distortion at length T: D(T) = sum_l sum_{tau<=T} w_l(T - tau) * c_l * 2^{-2 b_K,l} (+ V analogue)  [KV: error of the token written at tau is read with attention mass w_l(age); no propagation]  + sum_h g_h(T) * s_h * 2^{-2 b_S,h}  [state: s_h one-store distortion; g_h(T) = effective re-injection length = sum over stores of the propagated read gain, ~ min(T, 1/(1 - rho_h)) for white injection, smaller (measured, E-0139) for coherent re-rounding]. Bytes: KV grows as T * b_K, state is fixed. Lagrangian stationarity (reverse water-filling) gives per-unit bits b = 0.5 log2(gain / lambda), so b_S,h* - b_K,l* = 0.5 log2( g_h(T) s_h n_K,l / (W_l(T) c_l n_S,h) ) with W_l(T) the per-token attention read mass. Prediction: as T grows, KV bytes grow linearly so lambda rises; heads with g_h saturated (fast decay) lose bits, slow heads (g_h ~ T) keep them; KV per-token bits fall by about 0.5 log2 of the token-count ratio -> the best split shifts toward state at long T, matching E-0108 (fp32 state best at 8-16K)."
  rival: "Fixed split (KIVI g128 + GGA+PW at one ratio) or PM-KVQ's schedule: predicts the best split does not depend on state lifetimes g_h; under the rival the optimal state share is flat in T at fixed M."
  estimand: "(a) predicted vs measured best cell on the existing E-0108 / p62 grids (out-of-sample over T bins 0-4K, 4-8K, 8-16K); (b) the measured g_h(T) (replay) and W_l(T) (attention mass by age) constants; (c) paired accuracy of the model's (M, T) lookup vs the best fixed split at matched measured memory."
  poc: "Derivation first (Codex author, Claude proof review): stationarity and the split law under stated assumptions (additivity = cak1 A-assumptions; injection whiteness relaxed by measured g_h), plus the error of ignoring cross terms. Then constants from existing traces (no new generations): W_l(age) from p76 attention, g_h from E-0139 replay at widths 2-8. Then a retrospective prediction on E-0108 / p62 cells; only if it beats the rival's prediction, a dev accuracy run at 2 memories x 3 length bins."
  win_kill: "WIN: the law predicts the measured best cell in >= 2 of 3 length bins where the fixed split mispredicts, and the dev lookup beats the best fixed split by > 2 SE at matched memory. KILL: predicted split slope has the wrong sign vs E-0108, or constants fitted on 0-8K fail held-out 8-16K by more than the rival."
  secondary: "per-age KV bit schedule (old tokens lower) as a by-product of w_l(age); interaction with PW window (recent writes exact)."
  arithmetic: "derivation: CPU; constants: ~1 GPU-h on existing p76 traces; retrospective check: CPU; dev run if passed: ~30 GPU-h."
```

## PI-2 (after the user's G-80, still blind to codex.md)
```gaps
gaps:
- title: "KV: attention-statistics rate-distortion model that gives K and V their own bits per layer, per head and per token age from the softmax read (K error moves logits, V error is averaged by the attention weights)"
  root_question: "On Qwen3.5-4B's full-attention layers, does a closed-form KV cost from attention statistics predict accuracy-relevant KV error and allocate K/V bits better than KIVI's fixed K-per-channel / V-per-token split, KVmix's gradient layer scores and PM-KVQ's length schedule at equal KV bytes?"
  contribution: "Published KV mixed precision allocates by layer importance (gradient / KL / output error) or by length, with K and V treated alike or fixed by heuristic. The softmax read gives different laws: for small independent errors, V output error E||sum_i p_i dv_i||^2 = sigma_V^2 * sum_i p_i^2 (scales with attention concentration), while K error enters as logit noise q.dk_i/sqrt(d) and output error ~ (sigma_K^2 ||q||^2/d) * Var_p(v) (scales with attention spread times value spread). Peaked heads need V bits, diffuse heads with spread values need K bits; token age enters through p_i(age). This gives per-(layer, head, K|V, age) bits by reverse water-filling without gradients."
  source_type: "theory x papers (KIVI 2402.02750 K/V asymmetry; PM-KVQ 2505.18610; KVmix; MultiAlloc 2610.18642)"
  hypothesis: "cost_KV(l,h,X,b) = G_X(l,h) * 2^{-2b}, G_V = E_q[sum_i p_i^2] * sigma_V^2 * n, G_K = E_q[||q||^2/d * Var_p(v)] * sigma_K^2 * n (per age bucket); bits b = 0.5 log2(G / lambda)."
  rival: "KIVI fixed split + uniform bits; KVmix gradient layer scores; PM-KVQ progressive by length."
  estimand: "(a) rank agreement of predicted vs measured (fake-quant) layer-output error per (l,h,K|V,b) on p76 traces; (b) whole-model JSD of the model's plan vs each rival's at equal KV bytes (state fp32 / fixed); (c) MATH dev accuracy at 2-3 average KV bits."
  win_kill: "WIN: predicted cost ranks measured output error with Spearman >= 0.8 and the plan beats the best rival on JSD by > 2 SE and on dev accuracy. KILL: Spearman < 0.5 or plan ties KIVI within SE."
  arithmetic: "statistics from one forward over 24 traces: < 0.5 GPU-h; JSD screen: ~2 GPU-h; dev accuracy: ~10 GPU-h."
```

## PI-3 (state, after G-80/G-81, blind to codex.md)
```gaps
gaps:
- title: "State: re-injection-corrected gradient price (sensitivity x replayed injection, width-dependent) instead of GGA's one-step gradient-weighted rounding error"
  root_question: "Does pricing a GDN head's state width by its gradient sensitivity times the exactly replayed codec injection (which E-0139 showed is 130-270x below one-step and width-dependent) give better state plans than GGA+PW's one-step gradient-weighted allocation at 4-6 bits/value?"
  contribution: "GGA, STEP and PACE score state precision by one-step rounding error (optionally gradient-weighted). Coherent re-rounding of a gridded state makes the real injection far smaller and non-uniform across heads (top-20% set changes 28-33% in layers 6-11); a price that uses the replayed injection and the measured lifetime corrects exactly those heads."
  hypothesis: "price_h(b) = sum_t g_t^T Cov(replayed injection_h,b) g_t (2K Eq. 8 sensitivity, replayed injection); DP over heads at fixed bytes."
  rival: "GGA+PW rule; our 2K Eq. 8 one-step DP (current best: +3.7 at 9.09 MB, +16..19 at 7 MB group)."
  win_kill: "WIN: beats 2K Eq. 8 one-step DP on MATH dev at 7 and 9 MB by > 2 SE. KILL: ties within SE (then injection correction adds nothing at deployable widths)."
  arithmetic: "replay prices exist for widths 2-3 (E-0139 p1); widths 4-8 ~1 GPU-h; dev runs ~8 GPU-h."
```
