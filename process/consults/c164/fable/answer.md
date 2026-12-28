**1. Root cause.** A coarse width is not noise on a head but a change in how long it keeps old content, and a right close is signed in that retention.

Stored M̃ₜ₊₁ = Q_w(M̃ₜ + D(M̃ₜ) + Eₜ). Let γ_h(s; w) ≤ 1 be the surviving share of content of age s. Then

Δ logit P(right answer before memory is gone) ≈ Σ_h a_h(text)·(γ_h − 1) − ½ Σ_h g_h² σ_h²(w)

X keeps only the second term. I read a_h < 0 where old content stands in the model's own words and its state trace feeds re-derivation (maths), and a_h > 0 where it was written once and is read late (puzzles' deduced bindings).

Refuted if zero-mean noise of the cut's variance with γ restored (evidence only) reproduces both signs, or if the head-split fork finds gain and harm in the same heads and no state statistic separates the texts.

**2. Method: retention-signed closing price.**

- **Objective:** maximise J = ∫₀^T(w) λ_c(t)·exp(−∫₀ᵗ(λ_c + λ_w)) dt, with competing hazards of right close λ_c and wrong close λ_w, and wall T(w) set by bytes. A cut acts through T, λ_c and λ_w; none is squared.
- **Hazard model:** log λ_{c,w} = base + Σ_h a_h^{c,w}·(1 − γ_h(w_h))·u_h(t).
- **Runtime statistic:** u_h(t) is the head's write-once mass, a running mean of the innovation share ‖E + erase‖² / ‖E‖² (1 = new fact, 0 = rewrite of what is held). It is free at every write, one scalar per head.
- **Data:** made texts with constructed answers (arithmetic chains, binding puzzles built from a sampled solution) and calibration prefixes.
- **Signal:** free-running forks from a shared prefix with shared sampling noise, so outcomes are paired, not gradients. Heads are located by adaptive halving (layers, then heads). The whole-state effect is ±40 points per 100 texts, so each halving resolves at about 100 pairs, and "few heads carry it" bounds the rounds. The halving is for estimation only; units stay single heads.
- **Runtime rule:** G_h(t) = ΔJ of lowering h one step, given u_h(t).
  - If G_h > 0, cut now, whether or not memory is full.
  - At full memory, cut the largest G per byte, state and KV in one queue (KV: a = 0, flat price).
  - Harm grows with u_h at the cut, so a head due to fall is cut before its facts land.
- **Choice:** by head (a_h) and by text (u_h).
- **Head-split fork outcomes:**
  - Different heads carry gain and harm: the a_h table decides, and u_h only times the cut.
  - HX1017 also harms puzzles mid-text: the problem is the transition, which static widths cannot have, and u_h-at-cut is the method.
  - The same heads carry both and u_h does not separate: the proposal is dead.

**3. Why it is ours.**

- [Lost in Rounding, 2611.12127](https://arxiv.org/abs/2611.12127) shows rounding bias in a bf16 state lengthens thinking. It has one sign and one static fix, and chooses no widths.
- [PM-KVQ, 2505.18610](https://arxiv.org/abs/2505.18610) lowers KV progressively by squared sensitivity. KV damage is flat and unsigned, and it has no state.
- [DEER, 2504.15895](https://arxiv.org/abs/2504.15895) shows shorter thinking can be more accurate, but it acts on the output by confidence, not on memory.

None of them prices a cut as a signed change in the chance of a right close. I did not check the 26xx ids in facts.md beyond 2611.12127.

**4. Cheapest test (my estimate about 3 GPU-h, not measured).**

- Replay 50 maths and 50 puzzle fork prefixes to get u_h at token 6,144.
- Fork with only the top-u quarter of heads lowered against only the bottom-u quarter, same widths, one continuation, 4,096 tokens.
- **Prediction:** top quarter gives puzzles ≤ −25 points; bottom quarter gives puzzles ≥ −8 and maths ≥ +10.
- **Kill:** the puzzle difference between the quarters is under 10 points.

Accuracy test: X with G in place of its price, coefficients from made texts only, 200 items × 2 seeds at .50, at 4K / 8K / 16K.

**5. Expected gain over X at .50.** +4 / +3 / +2 points at 4K / 8K / 16K.

This comes from roughly a third of the texts ending beyond the wall (9.2 / 8.1 / 5.1), reached through shorter maths texts (−2,069 tokens in the fork), plus puzzle closing going from .90 back toward 1. Better ordering within the wall is worth only 0 to 2.

Confidence: 30 %.

Weakest point: u_h may not separate write-once from re-enterable content. The fork's maths gain is on texts selected as still thinking, and hazard gradients have already failed, so everything rests on forks being cheap enough per head.

Sources:
- [Lost in Rounding (2611.12127)](https://arxiv.org/abs/2611.12127)
- [PM-KVQ (2505.18610)](https://arxiv.org/abs/2505.18610)
- [Dynamic Early Exit in Reasoning Models (2504.15895)](https://arxiv.org/abs/2504.15895)
