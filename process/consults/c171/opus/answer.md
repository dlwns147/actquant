**1. Is the mechanism right?**

Half right. Noise does live where keys don't erase it. But on a linear account, "a narrower code makes more noise but shortens its life" doesn't happen: decay g passes through the row and column scales, and the erase step contracts error at the same rate for every width. What changes with width is how strongly rounding errors are correlated from one token to the next.

Let r_t be the rounding error at token t, and P the projection onto directions that queries read but keys rarely erase. Then:

- Error level: E(T) = Σ_s Σ_s' g^(2T−s−s') ⟨P r_s, P r_s'⟩ ≈ σ_b² · τ_b
- Effective life: τ_b = (1 + 2 Σ_ℓ ρ_b(ℓ) g^ℓ) / (1 − g²(1 − b̄(2−b̄)λ))
- Noise a write, relative to state energy: σ_b²/E ≈ κ²/(12 L_b²)
  - κ² = n·max²/E (how peaky the state is)
  - L_b = levels per scale
  - λ = how much key coverage a direction gets
  - ρ_b(ℓ) = correlation of a cell's rounding error with itself ℓ tokens later

Solving fact 3 for τ_b in the same head cancels κ. Relative lives (R·L²) come out as 6 bit 1, 4 bit 2.3, 3 bit 0.29, 2 bit 0.012.

Why 4 bit is the maximum:
- **6 bit:** the step Δ is far below the per-token change of a cell, so errors are close to white.
- **4 bit:** Δ is about the size of a write (b·|k_i|·|v_j − (Ŝᵀk)_j|). Nearest rounding swallows the same small increment in the same cells, token after token, so errors add up in amplitude (bias, ρ ≫ 0). Fact 3 fits this: rounding once is harmless (.0006), and unbiased random rounding halves the level (8.3–9).
- **3 bit:** the error soon grows large enough that the erase term b·k·kᵀe moves cells past Δ/2. Rounding turns white and the delta rule flushes the error, so life is short.
- **2 bit:** the dither makes successive errors cancel each other (ρ < 0), which is noise shaping.

**Refuting measurement (CPU, recordings you already have):** in the 4-bit head-17 replay, swap each cell's rounding error for that cell's error at a random other token. This keeps the error sizes but removes the correlation over time. Also compute ρ_b(ℓ) directly. The mechanism is refuted if:
- the shuffled run still ends at R ≥ 12, or
- Σρ·g^ℓ does not rank 4 > 6 > 3 > 2.

**2. The method that follows**

- **Price** for lowering head h to width b at cut time t_c, with T the text length:
  Price(h, b, t_c) = G_h · Σ_{t=t_c..T} R_{h,b}(t − t_c)
  - R_{h,b} is the build-up curve from the CPU write replay; you get all 768 heads × 4 widths from recordings.
  - G_h is the output-KL sensitivity to one injected unit of relative state error along the read direction. It is fitted once by injection, with no right/wrong labels.
- **What it changes in the choice:**
  - **Width:** each head gets its own ladder, and it can skip a peak (6→3 or 6→2 for heads like layer 0 heads 16/17), instead of a global 8>6>4>3>2.
  - **Timing:** heads that take long to build up (4-bit error was still rising at 4K) become cheap to cut late in the text and dear to cut early.
  - **Which head:** a high κ² combined with a long τ_b marks the dangerous heads.
- **Why the gradient price can't have it:** X treats rounding as white noise added once, so its price scales as 4^(−b). It cannot see ρ or the dead zone, so it says 2 bit is worst when 4 bit is. Its 2,048-token replays are also shorter than the 4-bit build-up, which fits X winning where damage is small and losing where the caps bind.
- **Why it is not one of the works in item 5:**
  - The price is set by how an error evolves in time under the deployed rounding rule, not by KL replays, gradients or decay weights.
  - The width ordering it gives is non-monotone.
- **Changing the write itself:** round in the eigenbasis U of the running key covariance, with the same total bytes.
  - Give each rotated row width ∝ ½·log2(q-energy_i · τ_i).
  - Rows the keys erase quickly get coarse codes, because their errors die. Rows that are read but never erased get fine codes.
  - Add the 2-bit dither pattern at every width so errors don't pile up at the same bytes.
  - Nothing is forgotten; only where the noise lands moves.

**3. Cheapest decisive test and forecast**

- **Test:** the shuffle and ρ check above, then the predicted R_{h,b} against the CPU replay for all heads and widths.
- **Kill numbers:** R(shuffled) ≥ 12 at 4 bit, or Spearman correlation < 0.7 across heads × widths.
- **Then on GPU:** the life-price plan at cap .50 against X's plan on the same 40 texts.
- **Forecast:**
  - KL at the end state of cap .50: about 440 nats (range 380–520) against X's 626.
  - With the rotated-basis write added: about 300.
  - Right answers at 8K, cap .50: about 60 % (59–61.5) against 58.2 %. Accuracy gains are likely smaller than KL gains and close to the noise.

**4. What is most likely already published?**

I did not search for these, so the names are unchecked:
- **"Stagnation" and swamping under nearest rounding** in low-precision recursive updates: Gupta et al. 2015 on limited-precision training; Connolly, Higham & Mary 2021 on stochastic rounding.
- **Error feedback / noise shaping** (sigma-delta).
- **Transform-coding bit allocation** by eigenbasis, which is classic.

Most at risk is the rotated-basis write: some Mamba/SSM state-quantization work (e.g. Quamba2) may already rotate the state. The new parts are the width ordering through ρ and the build-up-over-time price; check the 2611.x and 2610.x papers you list for a term that looks like ρ.
