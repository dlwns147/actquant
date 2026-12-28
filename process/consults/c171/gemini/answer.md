1. **Mechanism, derivation, 4-bit peak, and refutation**
Mostly right, with one key refinement: at 4-bit, nearest rounding does not merely keep a long life—it *lengthens* life past the natural decay via pinning, while 3/2-bit *shortens* life via quantizer shrinkage.

Exact update: $S_t = A_t S_{t-1} + U_t$, with $A_t = g_t(I - \beta_t k_t k_t^\top)$, $U_t = \beta_t k_t v_t^\top$. Linearize the quantizer (Bussgang): $Q_b(\tilde{S}_t) = (1-\gamma_b)\tilde{S}_t + \xi_t$, where $\gamma_b$ is effective shrinkage and $\nu_b = \mathbb{E}\|\xi_t\|^2 / \mathbb{E}\|\tilde{S}_t\|^2$ is uncorrelated noise per write. Content $S_t$ lives in the key-updated subspace $K$ (short life $L_\parallel$ from $I-\beta_t k_t k_t^\top$). Entrywise rounding leaks isotropic noise into the un-erased complement $K^\perp$ (fraction $f_\perp$), where $A_t$ decays only by $\rho_\perp \approx g_t \approx 1$. Since row/column scales track $\|\tilde{S}_t\|^2 \approx \|S\|^2 + E_\perp$, steady-state error-to-signal energy in $K^\perp$ is:
$$E_\perp / \|S\|^2 = \frac{f_\perp \nu_b}{1 - \rho_\perp^2(1-\gamma_b)^2 - f_\perp \nu_b} \approx \frac{f_\perp \nu_b}{2(1-\rho_\perp) + 2\gamma_b - f_\perp \nu_b} = (f_\perp \nu_b)\, L_b.$$
This fits Head 17 directly:
- 6-bit: $\nu_6 \approx 0.0006$, natural life $L_6 \approx 750 \Rightarrow 0.45$ (actual 0.44).
- 4-bit unbiased SR: $\gamma_4=0$, $\nu_4 \approx 0.012$, $L_4^{\text{SR}} \approx 750 \Rightarrow 9.0$ (actual 8.3–9).
- 4-bit nearest (the maximum): $\nu_4$ is $16\times$ larger than 6-bit, clipping/dead-zone $\gamma_4$ is still negligible, and weak decay $(1-\rho_\perp)|x| < \Delta_4/2$ rounds back to the same grid level (pinning, $\gamma_4^{\text{eff}} < 0$), doubling life to $L_4 \approx 1750 \Rightarrow 18\text{--}21$ (actual 18.0).
- 3-bit / 2-bit: dead-zone/clipping (3-bit) and coarse $\pm 1,\pm 3$ dithered clipping (2-bit, which also breaks pinning) make $2\gamma_b \gg 2(1-\rho_\perp)$, cutting $L_b$ to ~190 (3-bit, error ~10.2) and ~37 (2-bit, error ~5.2). Because $S_t$ in $K$ already has $L_\parallel \ll L_b$, $\gamma_b$ damps noise in $K^\perp$ far more than content in $K$.

**One refuting CPU measurement**: Project recorded $E_t = \hat{S}_t - S_t$ onto the bottom-eigenvalue (un-erased) subspace of $\sum_t \beta_t k_t k_t^\top$ and measure its energy share and lag-autocorrelation decay time $\tau_b$ at 6, 4, 3, 2 bits. If error is not concentrated in that subspace or $\tau_2 < \tau_3 < \tau_4$ fails, the mechanism is refuted.

2. **Method: price and write change**
**Price**: For head $h$, width $b$, remaining horizon $T$, let $(\rho_{h,i}^2, u_i)$ be eigenpairs of $M_h = \mathbb{E}[A_t^\top A_t]$, $w_{h,i} = \mathbb{E}[(q_t^\top u_i)^2]$ (weighted by local output sensitivity), $s_{h,i}^2$ normalized signal energy in mode $i$, and $(\nu_{h,b}, \gamma_{h,b})$ empirical per-step noise and shrinkage:
$$C(h,b) = \|S_h\|^2 \sum_{i=1}^d w_{h,i}\left[\frac{\nu_{h,b}(1-(\rho_{h,i}(1-\gamma_{h,b}))^{2T})}{1 - \rho_{h,i}^2(1-\gamma_{h,b})^2 - f_{h,\perp}\nu_{h,b}} + \left(\frac{\gamma_{h,b}\, s_{h,i}}{1 - \rho_{h,i}(1-\gamma_{h,b})}\right)^2\right].$$
Allocate on the lower convex hull of $(-\text{bytes}(b), C(h,b))$.
- **Changes in choice**: Keeps slow, un-erased heads (e.g., L0 H16–17) at 6/8-bit longer; when forced below 6-bit, **skips 4-bit (dominated) straight to 2-bit**, freeing bytes for other heads; allows 4-bit only late in generation (small $T$).
- **Why X cannot have it**: First-order gradient prices perturb $S_h$ statically/linearly; they are separable and monotone in $b$, missing multi-step scale feedback, pinning, and code-dependent $\gamma_{h,b}$ that invert $4 > 3 > 2$.
- **Why not in (5)**: No KL replays (LoopKV); not monotone first-order gradients (GGA+PW); not scalar-$g_t$ decay weights (misses key-erasure anisotropy and $\gamma_b$ inversion); not stochastic rounding or scale-clipping heuristics.

**Write change (same bytes, no added forgetting)**:
(a) **Scale-factored decay**: absorb $g_t$ into the existing per-row FP scale ($r_i \leftarrow g_t r_i$) instead of shrinking quantized entries before rounding, eliminating pinning without adding forgetting.
(b) **Tumbling 8-write block-flush**: flush the existing 8-write queue as an 8-write batch every 8 tokens (one re-quantization per 8 tokens) instead of a 1-token rolling FIFO, cutting $\nu_b$ by $8\times$ at zero extra bytes.

3. **Cheapest decisive test, kill numbers, and cap-0.50 forecasts**
- **CPU test**: Replay L0 H16–17 at 4-bit with scale-factored decay + tumbling 8-write flush. **Kill**: window 2048–4096 error $> 3.0$ (vs 18.0/22.7; forecast ~1.5).
- **Model test**: Convex-hull price alone at cap 0.50 on the 40 texts. **Kill**: KL $> 430$ nats (vs X 626, must beat H's 29% margin). With write change: **kill** KL $> 250$ nats.
- **Cap-0.50 forecasts (8K)**: Price only: **KL ~385 nats** (360–410), **right answers ~63.5%** (X 58.2%). Price + write change: **KL ~175 nats** (140–210), **right answers ~68.5%**.

4. **Most likely already published**
- Nearest-rounding limit-cycle pinning in recursive linear filters (classical IIR/DSP, Jackson/Sandberg; echoed by 2611.01864).
- Bussgang linearization and Lyapunov quantization-noise analysis (Bussgang 1952; Widrow & Kollár).
- Floating-scale / block-floating-point decay factoring (classical DSP; adjacent to 2610.15139).
- Convex-hull Lagrangian bit allocation over dominated rate-distortion widths (Shoham & Gersho 1988).
- Chunked/batched recurrent state updates (standard in DeltaNet/Mamba training, though tumbling an inference queue to kill re-quantization resonance is application-specific).
