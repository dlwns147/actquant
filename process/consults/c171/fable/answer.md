**1. Mechanism: half right.** "Noise a write × life" holds only below a threshold; above it, the code's range sets the level, not the keys.

- **Derivation.** The error obeys e' = g(I − b k k')e + r. The scales follow the stored state, noise included, so the step is Δ² = κ·E_Q/(n·L²), with L = 2^(bits−1) and n = 128². Rounding injects ε_b·E_Q a token, ε_b = ρκ/(12L²), where ρ is the share of elements re-rounded. Removal in key-covariance direction i is λ_i = 1 − g²(1 − b(2−b)c_i); unerased directions have λ = 1 − g².
- **Level.** With a_b = ε_b/λ, the relative error is a/(1−a) for a < 1.
- **Why 4 bit.** 6 bit gives .44, so a₆ ≈ .31. Then a₄ = 16·a₆ ≈ 4.9, above 1: noise feeds the scale and the scale feeds the noise. Growth stops only when the codes fill the range, a walk in a box of L levels. That gives a plateau ∝ L and a time to reach it ∝ L². Your data fit this: 2/3/4 bit level off near 5/10/18+ after roughly 100/700/4,000 tokens. So 4 bit is the widest width above the threshold. I expect 5 bit (a ≈ 1.2) to be worse still, but slowly.
- **Nearest rounding.** It doubles the level (18 vs 8.5) because erase increments, about b·|k_i|·L steps, fall under half a step at L = 8 and are dropped.
- **Refuting measurement.** Take the error of head 17 at token 4,096 and project it on the eigen-directions of Σ b k k'. The mechanism says energy ∝ 1/λ_i at 6 bit. If the rank correlation is below .5 at 6 bit, the key story is wrong. I forecast it holds at 6 bit and is nearly flat at 4/3/2 bit, where the box sets the life.

**2. Method: change the write first, then price by the threshold.**

- **Write rule (idempotent lazy fold).**
  - Carry g in one exact scalar per head; freeze row and column scales between folds.
  - Keep each write as an exact rank-1 pair in the existing queue: (k_t, u_t = b(v_t − g·S_t'k_t)), with S_t including pending pairs. Read q'Q + Σ(q'k_i)u_i'.
  - Fold m pairs into the codes at once, with a rounding offset fixed per element, so an untouched element keeps its code.
  - Effect: a_b falls by m and increments are m times larger against the dead zone. With m = 8, a₄ ≈ .6 and the level is about 1.5 instead of 18. No content is forgotten.
  - This assumes the current queue does not already defer rounding; your "rounded again at every token" suggests it does not.
- **Price.** P(h,b) = s_h·E_h·Φ(a_{h,b})·min(1, T_rem/τ_b).
  - Φ = a/(1−a) below the threshold, c·L above it; τ_b ≈ 30·L² tokens.
  - a_{h,b} comes from the head's own g, b and key spectrum.
  - s_h is KL per unit read error, from one label-free 6-bit probe.
- **What changes in the choice.**
  - Which head: those with large λ go first.
  - Which width: a head above the threshold skips 4 and 3 bit, staying at 6 or jumping to 2.
  - When: 4 bit is cheap only if T_rem ≪ τ₄.
- **Why the gradient price cannot have it.** It sees one rounding (Δ², monotone in width) over 2,048 tokens, shorter than τ₄. A self-fed multiplicative gain has no first-order term.
- **Versus the works in 5.** 2611.01864 and 2610.15139 describe the accumulation and the runaway. The per-head threshold from writes, the non-monotone ladder and the deferred idempotent fold would be ours. I could not check those papers, so this rests on your one-line summaries.

**3. Test and forecasts.**

- **Test.** The fact-3 CPU replay, head 17, 4 bit, with the m = 8 fold.
- **Kill number.** Relative error in 2,048–4,096 above 5. Forecast 1–2, against 18.
- **KL at cap .50.** About 250 (range 180–350) with the new write. With the price alone, about 450.
- **Right answers.** 60–61 % against 58.2 %. This is a weak forecast: the uncut level is not given.

**4. Most likely already published.**

- **Fixed-point recursive filters.** The mechanism is their roundoff-noise theory: noise gain, dead band and limit cycles, and error feedback (Jackson 1970; Mullis–Roberts 1976).
- **Low-precision training.** Small updates lost under nearest rounding, fixed by stochastic rounding or Kahan carry (Zamirai et al. 2021, "Revisiting BFloat16 Training").
- **The fold.** A deferred low-rank fold resembles delta buffers. I expect 2611.01864 to hold the unbiased-rounding half already.
