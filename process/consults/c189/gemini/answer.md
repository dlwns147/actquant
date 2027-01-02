**Disclosure on sources:** I did not open external web pages directly in this session. Papers cited with URLs below are read via the local survey extracts (`s1_control.md`–`s5_when.md`) and `search_web` summaries; classic quantization-noise/IIR feedback theory is from memory.

---

### 1. Root Cause

Two distinct mechanisms explain why (a) no allocation score beats simple published orders, and (b) no single state code works across both architectures as precision falls.

**(a) Why no score beats simple orders (Contribution 1).** Once lowering is executed lazily—one unit on demand when the next token exceeds memory $M$—any fixed monotone chain $c_0 > c_1 > \dots$ is pointwise optimal in time if re-coding is path-independent (`s5_when.md`), already yielding **+2.7 [1.1, 4.3]** counter lines on Qwen3.5-4B and **+4.3 [3.5, 5.1]** on Falcon-H1R-7B over two-lot schedules (`facts56.md`). At cap `.50`, every plan reaching the limit is forced to put **all KV heads and 617–674 of 768 state heads at 2 bit** (`facts55.md`), collapsing the terminal degrees of freedom. Consequently, permuting KV order (`-0.2` Qwen, `+0.9/+1.2` Falcon), state order (`-0.2` Qwen, `-0.9` Falcon), or the KV-vs-state exchange rate by $16\times$ (`+0.4`, `+0.9` n.s.) moves almost nothing (`facts56.md`).

**(b) Why every fixed state code fails across architectures and falling widths (Contribution 2).** With quantizer $Q_{b_t}$ applied once every $m$ writes ($m=1$ for W1; $m=9$ for tumbling-block W9 using the existing 8-write PW queue), the stored state $\hat S_t = Q_{b_t}(\Phi_{t,t-m}\hat S_{t-m} + \Delta_m)$ accumulates error
$$E_t = \hat S_t - S_t = \sum_{k} \Phi_{t,km}\, e_k, \qquad e_k = \underbrace{-\gamma(b,m)\,\Delta_k}_{\text{coherent deadband bias}} + \underbrace{\eta_k}_{\text{zero-mean noise}}.$$
Over a head's effective memory horizon $L_h = (1 - \bar a_h^2)^{-1}$ (or $L_h/m$ flushes), the **normalized steady-state variance** of unbiased stochastic rounding (SR) relative to peak column amplitude $M_c = q_{\max}(b)\Delta_b$ is
$$\nu_h(b, m) \;=\; \frac{\mathrm{Var}_{\text{SR}}(E_{t,ic})}{M_c^2} \;\approx\; \frac{1}{6\, m\, (1 - \bar a_h^2)\, q_{\max}(b)^2}, \qquad q_{\max}(b) = 2^{b-1}-\tfrac{1}{2}.$$
This single dimensionless number separates two incompatible regimes that a head crosses as $b_h(t)$ falls from $8 \to 2$ bit:
- **Bias-dominated regime ($\nu_h \ll 1$, e.g., 8–6 bit):** Deterministic RTN ($m=1$, W1) stalls whenever $|\Delta_1| < \Delta_b/2$, accumulating coherent bias linearly ($O(L_h)$).
  - *For:* At 8 bit (nothing lowered), exact minus W1 is **+4.2 counter lines** on Qwen (**+3.5 [1.8, 5.3]** recovered by W9 alone) and **+3.1 [1.0, 5.7]** on Falcon (`facts56.md`). On Falcon, published SR recovers **+1.6 [0.2, 2.9]** at 8 bit and matches exact inside the method (**-0.32 [-1.29, 0.56]**, step 435, `facts57.md`).
- **Variance-dominated regime ($\nu_h \gtrsim 1$, e.g., 4–2 bit on slow heads):** For $a_h = 0.995$ ($L_h = 100$) at $m=1$, $\nu_h$ jumps from $0.001$ at 8 bit to **$0.34$ at 4 bit** (RMS noise $= 58\%$ of peak range!) and **$1.85$ at 3 bit** ($136\%$). In GatedDeltaNet, $A_t = a_t(I - \beta_t k_t k_t^T)$ broadcasts every row's noise across all $d_k$ rows via $k_t(k_t^T \eta_{t-1})$ and inflates dynamic column scales $\Delta_{b,t+1} = \max_i |\hat S_{t,ic}|/q_{\max}$ (scale-state feedback).
  - *For:* Published SR on Qwen gives **1.6× worse KL at 8 bit and 24× at 4 bit** (`facts56.md`), and MATH **-10.4 pp** (`tried.md` E-0175); at 3–2 bit W1/R1 run away to **$10^{11}$** read error (`facts55.md`). Meanwhile W9 ($m=9$, RTN) cuts 8-bit read error to **0.21×** W1, but still stalls at 4–3 bit (**1.10×**, **1.04×** read error, `facts55.md`).
  - *Against:* On Qwen 8K reasoning at `.50`, W9 loses **-7.0 [-10.5, -3.5]** points to W1 (5.75 before the first 3-bit cut) **via later endings** (`facts55.md`, `facts57.md`), because W1's deadband erasure accidentally mimics faster decay (`2611.40077`) and shortens overthinking.

---

### 2. Gap

Nearest published works (all from `s1`–`s5` / `search_web`, not opened directly):
- **Lost in Rounding** (`https://arxiv.org/html/2611.12127`) and **Quantized Optimizer States** (`https://arxiv.org/html/2603.16731`): diagnose RTN stalling in recurrences and prescribe fixed-width SR at every step ($m=1$).
- **SEED** (`https://arxiv.org/html/2611.06084`) and **Plane** (`https://arxiv.org/html/2612.02307v1`): buffer writes before periodic truncation or code dense INT8 states, at fixed rank/width.
- **Weyl dither** (`2609.39185`), **BDR** (`2610.15709`), **scale-runaway analyses** (`2610.15139`, `2611.01864`): apply one static rounding rule per write.
- **PM-KVQ** (`https://arxiv.org/html/2505.18610v2`), **Downshift** (`https://arxiv.org/html/2612.18060`), **MemPrice** (`https://arxiv.org/abs/2610.24955v1`): lower precision on demand for KV/items, never a rewritten recurrent state.

**What all of them assume that is wrong here:** Every state quantizer assumes **a single stationary regime**—either $\nu_h \ll 1$ (fixed 8–16 bit, where SR is safe) or fixed RTN—and applies it at $m=1$. Under dynamic falling widths ($8 \to 6 \to 4 \to 3 \to 2$ bit), the same head crosses $\nu_h(b_h(t), m) \approx 1$ mid-generation, so every static rounding policy fails at one end of the ladder.

---

### 3. Hypothesis

**Proposal (one fundamental proposal, serving Contribution 2):** Combining (i) tumbling-block flushing of the existing 8-write PW queue ($m=9$, cutting rounding frequency and SR variance $9\times$ at zero extra bytes) with (ii) **$\nu_h$-adaptive Wiener-randomized rounding** and inward scale clamping eliminates both 8-bit deadband stalling and 4–2-bit SR variance explosion across GatedDeltaNet and Mamba-2.

**Falsifying numbers:** Refuted if, on Qwen3.5-4B, (a) offline 4-bit replay KL fails to drop below **1.2×** W1 (published SR is 24×), OR (b) on `.50` counters, it fails to beat W1 by at least **+2.0 lines** (lower 95% CI > 0) while matching Falcon's SR accuracy within **0.5 lines**.

---

### 4. Method (Contribution 2)

1. **Tumbling PW flush (every $m = K_{\text{PW}}+1 = 9$ writes, 0 added bytes):** Hold incoming writes in the existing 8-write PW queue without re-quantizing $\hat S$. Every 9th token, apply all 9 writes in FP32 to produce $S_k^{\text{pre}} = \Phi_{k}\hat S_{k-1} + \Delta_k$, then quantize once.
2. **Pre-rounding scale & inward boundary clamp:** Compute per-column scale $s_c = \max_i |S_{k,ic}^{\text{pre}}| / q_{\max}(b_h)$ from $S_k^{\text{pre}}$ *before* rounding; clamp quantized integers strictly to $[-q_{\max}, q_{\max}]$ so extreme entries cannot round outward and trigger scale-state feedback.
3. **Parameter-free $\nu_h$-adaptive randomized rounding:** Track each head's running mean squared decay $\bar a_h^2$ (updated via EMA on the gate $a_{h,t}^2$; 1 float/head). At flush $k$, compute the Wiener weight from the head's current width $b_h(t)$:
   $$\nu_h(t) = \frac{1}{6\, m\, (1 - \bar a_h^2)\, q_{\max}(b_h(t))^2}, \qquad \alpha_h(t) = \frac{1}{1 + \nu_h(t)} \in (0,1).$$
   For each entry $x = S_{k,ic}^{\text{pre}}$ with fractional grid position $u = x/s_c - \lfloor x/s_c \rfloor \in [0,1)$ and uniform $r \sim U(0,1)$ (Philox/counter hash), round up if
   $$r < p_h(u) \;=\; \alpha_h(t)\, u \;+\; \bigl(1 - \alpha_h(t)\bigr)\,\mathbf{1}\!\left[u \ge \tfrac{1}{2}\right].$$

**Behavior:** At 8–6 bit ($\nu_h \ll 1$, $\alpha_h \to 1$), $p_h(u) \to u$ (**SR on 9-write blocks**: zero deadband, $9\times$ lower variance than W1+SR). As $b_h(t)$ drops to 4–2 bit on slow heads ($\nu_h \gtrsim 1$, $\alpha_h \to 0$), $p_h(u) \to \mathbf{1}[u \ge 1/2]$ (**RTN**, killing variance explosion), while fast heads ($1-\bar a_h^2$ large) stay unbiased.
**Cost:** **0 bytes/request** (3 KB shared for $\bar a_h^2$ across 768 heads); **9× fewer state quantizations/token** than W1, reducing state-kernel time while adding one scalar multiply-add per element at flush.

---

### 5. Cheapest Test That Kills It

1. **Saved outputs / offline replay (0.5 GPU-h):** On the 24 saved Qwen3.5-4B trajectories (`facts55.md`), replay fixed widths 8, 6, 4, 3, 2 bit and the `.50` falling schedule comparing W1, W9-RTN, W1-SR, W9-SR, and $\nu_h$-adaptive W9.
   - *Forecast:* $\nu_h$-adaptive W9 matches W9-RTN/W9-SR at 8 bit ($\le 0.25\times$ W1 read error, loss $< 0.05$) and eliminates W1-SR's 4-bit KL blowup (KL $\le 1.05\times$ W1 vs $24\times$) and W1/W9-SR's 2–3-bit runaway. Kill immediately if 4-bit KL $> 1.2\times$ W1.
2. **Free generation (< 6 GPU-h):** Run `.50` counters on Qwen3.5-4B (100 texts × 2 seeds) and Falcon-H1R-7B (100 texts × 2 seeds) inside the existing lazy joint method, plus Qwen 8K `.50` to log both content and ending length.
   - *Forecast:* Qwen counters **+3.0 to +3.8 lines** over W1 (above the 1.9 bar); Falcon counters within **±0.3 lines** of SR/exact.

---

### 6. Largest Gain Still Possible (and Where Room Vanished)

- **Contribution 2 (State codec, this proposal):** Up to **+4.2 counter lines** on Qwen3.5-4B (`exact - W1` at 8 bit = `+3.5` W9 + `+0.7` left, `facts56.md`), and **+3.1 lines** over W1 on Falcon-H1R-7B (already captured on Falcon by published SR, `-0.32` vs exact, `facts57.md`).
- **Contribution 1 (Score + search): NO ROOM LEFT above the 1.9-line / 3-point bars** under the current setting. `nothing lowered - method` on `.50` counters is only **+1.0 [-0.2, 2.3]** (Qwen) and **+0.7 [-0.5, 1.9]** (Falcon), and no MATH/Zebra/KOR row shows $>3$ points (`facts56.md`, `facts57.md`). **Three assumptions made the room vanish:**
  1. Using **8-bit W1** as the "nothing lowered" ceiling buried `+4.2 / +3.1` lines of state-codec loss inside the ceiling itself.
  2. Fixing cap `.50` forces **100% of KV and 80–88% of state heads to the 2-bit floor**, leaving lazy lowering with almost nothing for a head score to differentiate.
  3. Keeping non-nested min-max affine KV codes along `4 -> 3 -> 2` puts the remaining **+2.0 [0.6, 3.4]** lines of Qwen KV loss into re-rounding distortion (`s5_when.md` G1; step 438: `+2.42` recall slips/100 lines at `-> 2 bit`), not head ordering.

---

### 7. Strongest Argument Against This Proposal

1. **Falcon gains no accuracy over published SR:** On Falcon-H1R-7B, plain `m=1` SR already matches exact state inside the method (`-0.32 [-1.29, 0.56]`, `facts57.md`), so the accuracy win over published SR is **Qwen/GDN-only** (Falcon gains only kernel speed and low-width stability).
2. **Capped reasoning may still drop vs W1:** Because W1's deadband erasure accidentally shortens Qwen's overthinking, a more faithful state codec will likely lengthen 8K `.50` reasoning toward the exact model (just as W9 lost `-7.0` points via later endings), making gains visible on content tasks (counters) rather than capped MATH/Zebra.
3. **Once 8-bit loss is fixed, falling widths may hurt:** W1 showed `-0.25` lines for falling vs fixed 8-bit state only because 8-bit W1 was already damaged by 4.2 lines; if 4–2-bit RTN ($\alpha_h \to 0$) re-introduces stalling once heads drop, part of the 8-bit gain will erode late in long texts.
