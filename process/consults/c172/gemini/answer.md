1. Yes, for fixed-trajectory fidelity (minimizing KL on a given text) with reactive lowering, little room remains. At 8K .60 and .80, zero texts hit the memory wall, yet X already gets 88–89% on puzzles and 40–44% on maths (matching full precision's ~45% completion rate, with only 1–3% ended wrong). At .50, maths is unchanged (40/57/3); only puzzles lose 15 points to memory exhaustion (~8–10 points total ceiling). Fact 4 confirms why: KV causes 71–95% of damage and hits 2-bit regardless of state order, while tighter KL proxies suffer selection bias and lower KL does not raise accuracy (Fact 6). Meaningful room exists only in changing generation length T, not fixed-text KL.

2. The root problem specific to state + KV under one growing budget B = M_S(b_S) + T * m_KV(b_KV) is closed-loop length elasticity: lowering a state head frees O(1) state bytes directly, but alters T and therefore changes the O(T) KV footprint. Published methods treat T as fixed.

In GatedDeltaNet, re-rounding S_t every token injects cumulative quantization noise into slow-decay heads (g_t near 1), collapsing their effective SNR over O(1/(1-g)) steps. In maths, this washes out low-amplitude hesitation and backtracking signals carried across long reasoning loops, raising closure-token (</think>/EOS) relative logits and breaking rumination (median 11,288 to 4,212 tokens). In puzzles, the same SNR collapse corrupts discrete long-range bindings (grid cells) and open syntax state (JSON commas) while still allowing confident closure (ended wrong: 1% to 21%).

Confirming or refuting evidence:
- Tokens: lower rate of backtracking phrases ("Wait", "recheck") and loop n-grams in maths before token 5,120; long write-to-read token distance for corrupted grid cells and missing commas in puzzles.
- Logits: higher closure margin (z_close - max_{w!=close} z_w) at maths step boundaries; top-1 flips among valid grid symbols or punctuation (',' vs ']') at low entropy in puzzles.
- Reads: relative read error ||q_t'(S_t^{2b} - S_t^{8b})||_2 / ||q_t' S_t^{8b}||_2 on the 162 slow heads peaking specifically at maths backtracking tokens and puzzle grid/JSON tokens.

3. Elasticity- and Sensitivity-Aware Joint Queue (ESQ).

Observes: Offline (from X's existing 2,048-token closed-loop replays, label-free): fixed-text damage D(u) and length elasticity gamma(u) = E[-Delta T / Delta b_u]. Online (every W=256 tokens): KV bytes/token m_KV(t), remaining budget B_rem(t), smoothed closure probability lambda_t = p_bar_t(close) giving projected remaining length T_hat(t) = min(1/lambda_t, T_max - t), block-read repetition rho_t = max_{b'<b} cos(r_bar_b, r_bar_{b'}), output entropy H_t, and live read perturbation eps_t(h) = ||q_{t,h}'(Q_b(S_{t,h}) - S_{t,h})||_2 / (||q_{t,h}' S_{t,h}||_2 + eta).

Exact formula: Let live sensitivity s_tilde_t(h) = [eps_t(h) / (H_t + delta)] normalized by its replay mean (s_tilde_t = 1 for KV). Lower unit u when its effective damage per total freed byte falls below the live shadow price mu_t (marginal KL/byte of the KV drop required whenever m_KV(t) * T_hat(t) > B_rem(t)):
  D(u) * s_tilde_t(u) / [Delta B_static(u) + m_KV(t) * gamma(u) * rho_t * T_hat(t)] < mu_t.

Difference from X and XW: Unlike X, ESQ prices O(T) KV savings via gamma(u) and acts proactively before hitting the memory wall. Unlike XW, it never slams slow heads at token 0; it acts only when stalling (rho_t * T_hat high) and protects heads with high s_tilde_t. It uses no hand rules or added forgetting knob—only existing bit-widths driven by budget economics. Puzzles are preserved because low-entropy grid/JSON tokens have high s_tilde_t(h) and lower rho_t, shielding slow heads during exact tracking and formatting.

4. Cheapest decisive test (~2.5–3 GPU-hours):
- Diagnostic (1 GPU-h): on 40 unseen texts (20 maths, 20 puzzles), measure replay gamma(h) and online (s_tilde_t, rho_t, T_hat); check that s_tilde_t on puzzle grid/JSON tokens is >= 1.5x higher than on maths rumination tokens.
- Free continuations (1.5–2 GPU-h): run ESQ on the 400 texts at 8K .50 (plus a 100-text check at 8K .60).

Kill number: Kill ESQ if 8K .50 gets maths < 75% OR puzzles < 82% (failing to protect puzzles while capturing most of XW's maths gain).

Forecast:
- 8K .50: maths 78–84%, puzzles 81–85% (total ~80–84% vs X 58.2%, XW 79.5%).
- 8K .60: maths 76–82%, puzzles 85–88% (total ~81–85% vs X 67%, XW 80%).

5. If the diagnostic shows live s_tilde_t(h) and rho_t cannot separate maths rumination from puzzle tracking, then bits-only monotonic lowering on one text has no clean contribution—any maths gain reduces to an unprincipled forgetting trade-off (2611.40077). The smallest setting change that opens one is reversible per-phase state precision (restoring state heads to 8-bit for new writes once structured output begins, at O(1) byte cost) or token-position KV allocation coupled with state, which directly attacks the 71–95% KV damage wall without relying on accidental shortening.
