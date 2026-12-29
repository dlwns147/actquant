### 1. Why Every Non-Gradient Score Lost to X (and Competing Accounts)

**One supported reason: selection bias (winner’s curse) from low signal-to-noise ratio when pricing 832 units without an adjoint.**
A greedy min-price-per-byte queue over 768 state heads and 64 KV heads actively selects units whose damage is *underestimated*. Direct single-unit JSD/KL fails this regime because 3 tokens carry 37–92% of a text’s recall KL and single-head effects sit near numerical noise (E-0174: $\sim 10^{-5}$). Joint-cut KL regression (steps 236b/240b/243) trades this for colinearity/fit noise, so the queue picks underpriced units (+6.1% [4.8, 7.6] KL on gradual queues). Write-only metrics (G-0165) omit output sensitivity; whole-text metrics cannot price single units. By contrast, X’s adjoint computes all 832 sensitivities in one backward pass with zero finite-difference or regression noise, contracted with each head’s exact accumulated write error.

**Competing explanation (horizon/dynamics):** Non-gradient scores lost not from SNR, but because short windows (512 tokens, E-0118/E-0128) missed post-cut error buildup (25.8 to 66.0 m nats per 512 tokens).

**Refuting fact:** Compute variance-reduced, fp32-compute single-head KL on the same 32 calibration texts and 2,048-token horizon as X across two disjoint 32-text splits. If split-to-split rank correlation on the 200 cheapest units is $\ge 0.95$ (matching X’s SNR) *and* its queue still loses to X on held-out KL, SNR/winner’s curse is refuted.

**Still unexplained / reframing:** The right question is not how to avoid gradients, but how to fix X’s **exact-base failure**: when 623 state heads reach 2 bit on interleaved counters, X drops from 51% to 33%, and further cuts priced 0.1–7 m nats crash it to 5%. Two causes compete—(a) **operating-point shift** (exact-base prices break under 3.2–3.5× scale drift and 600+ low-bit heads) vs. (b) **lagged buildup** from earlier cuts. Pending run `r3759` settles (a) vs. (b).

---

### 2. Score and Search: Staged Path-Dependent Adjoint Queue (SPAQ)

At the unquantized base $\pi^{(0)}$, $p_{\pi^{(0)}} = p_0$, so $\nabla \mathrm{KL}(p_0 \| p_{\pi^{(0)}}) = 0$; X must use a zero-interaction 2nd-order Fisher term. Once the queue reaches a lowered allocation $\pi^{(s)}$, $p_{\pi^{(s)}} \neq p_0$, so the exact 1st-order teacher-KL adjoint becomes nonzero and captures cross-unit error amplification across all 832 units in **one backward pass** (keeping the adjoint’s SNR).

**Units & menu:** 768 state heads $w \in \{8,6,4,3,2\}$ (start 8, PW on all); 64 KV heads ($8 \text{ layers} \times 4 \text{ heads} \times \{K,V\}$), $w \in \{4,3,2\}$ (start 4). Exact packed byte deltas: constant $\Delta B_u(w \to w')$ for state; $\Delta B_u(w \to w', T) = \Delta b_u(w \to w') \cdot T$ for KV (128-token exact window).

**Score at stage allocation $\pi^{(s)}$:** On X’s $N=32$ calibration texts and $H=2,048$-token decode window (clean FP-state/4-bit-KV teacher logits $p_0$ cached once), run one forward+backward pass under $\pi^{(s)}$ to obtain:
- $g^{\mathrm{KL}}_{u,n,t}(\pi^{(s)}) = \nabla_{y_{u,n,t}} \mathrm{KL}\!\left(p_0(\cdot|x_{<t}) \,\|\, p_{\pi^{(s)}}(\cdot|x_{<t})\right)$,
- $g^{\log}_{u,n,t}(\pi^{(s)}) = \nabla_{y_{u,n,t}} \log p_{\pi^{(s)}}(x_t | x_{<t})$,

where $y_{u,n,t}$ is unit $u$’s readout. Replay unit $u$’s codec from current width $w_u = \pi^{(s)}_u$ to $w' < w_u$ on the inputs recorded *under $\pi^{(s)}$* to get the real perturbation $\Delta y_{u,n,t}(w_u \to w' \mid \pi^{(s)})$. Define the per-token incremental KL price:
$$P_u(w_u \to w' \mid \pi^{(s)}) = \max\!\left(0,\; \frac{1}{NH}\sum_{n=1}^N\sum_{t=1}^H \left\langle g^{\mathrm{KL}}_{u,n,t}(\pi^{(s)}),\; \Delta y_{u,n,t}(w_u \to w' \mid \pi^{(s)}) \right\rangle\right) + \frac{1}{2}\max\!\left(\bar{I}_u(\pi^{(s)}),\; \bar{S}_u^2(\pi^{(s)})\right)$$
where $\bar{I}_u, \bar{S}_u^2$ are X’s exact 2nd-order terms evaluated with $g^{\log}(\pi^{(s)})$ and $\Delta y(\cdot \mid \pi^{(s)})$.

**Noise handling:** (1) Simultaneous adjoints eliminate finite-difference/fit winner’s curse; (2) $\max(0, \cdot)$ on the 1st-order term forbids chasing text-specific negative-KL cancellation noise while pricing systematic amplification; (3) $\max(\bar{I}_u, \bar{S}_u^2)/2$ matches X without added constants.

**Search & queue:** Partition total cuts from $\pi^{(0)}$ to all-lowest into $S=4$ equal stages (0%, 25%, 50%, 75% of cuts; $S=1$ recovers X). Within stage $s$, whenever memory fills at token $T$, apply:
$$(u^*, w'^*) = \arg\min_{u,\, w' < w_u} \frac{P_u(w_u \to w' \mid \pi^{(s)})}{\Delta B_u(w_u \to w', T)}$$
(over each unit’s lower convex hull). At each stage boundary, freeze $\pi^{(s+1)}$, recompute $P_u(\cdot \mid \pi^{(s+1)})$, and continue. The resulting schedule $\{(T_k, u_k, w'_k)\}$ is precomputed offline: zero runtime overhead over X.

**Cost:** $S=4$ pricing passes using `price271f.py` ($\approx 0.3\text{–}0.4$ GPU-h/pass) $\approx \mathbf{1.2\text{–}1.6}$ **GPU-h**.

---

### 3. Cheapest Decisive Test (< 3 GPU-h), Kill Criterion, and Forecast

First read `r3759` (0 GPU-h): if lagged damage explains all late collapse, SPAQ cannot fix that mechanism. Otherwise, at cap `.50` (4K/8K target, 128-token window):
1. Compute SPAQ ($S=4$) and ablation SPAQ-2nd ($S=4$, omitting the 1st-order $\nabla\mathrm{KL}$ term) on the 32 calibration texts (~1.5 GPU-h).
2. Measure held-out teacher-forced $\mathrm{KL}(p_0 \| p_{\pi(T)})$ on 32 disjoint texts at tokens 2K, 4K, 5K, and 6,285 for X, SPAQ, and SPAQ-2nd (~1.0 GPU-h; total **~2.5 GPU-h**).

**Kill criterion:** Kill if at token 5K–6.285K SPAQ reduces held-out KL by **< 10%** vs. X (or 95% paired CI includes 0), or if 75%-stage prices have Spearman $\rho \ge 0.95$ with X’s exact-base prices.
**Forecast:** Unknown; measure the 50%/75% rank shift and `r3759` first (E-0144/step 275 tested KV-only shifts, never 600+ low-bit state heads).

---

### 4. Nearest Published Work and Record Check

- **GGA+PW (`arXiv:2610.39931`):** Static exact-base gradient + DP for state only; lacks dynamic KV+state queue, path-dependent re-pricing, and $\nabla\mathrm{KL}$ cross-term.
- **PM-KVQ (`2505.18610`), Downshift (`2612.18060`), Geodesia-KV (`2608.23599`):** Progressive KV only, static sensitivity order.
- **Joint KV+state (`2611.38968`):** Uniform static grid + 16-bit residual; no per-head dynamic lowering.
- **CASA (`2609.25916`) & IMPQ:** Cross-layer interaction search for static weights; not a growing-token adjoint queue for state+KV.

**Quote conflict noted:** `question.md` allows pricing at a lowered allocation, whereas `user_words.md` G-57 rejects an *all-2-bit* base ("already too damaged"). SPAQ obeys G-57 by starting at $\pi^{(0)}$, re-pricing only at intermediate trajectory states $\pi^{(s)}$, and always differentiating KL against the clean teacher $p_0$. Also, `user_words.md` (G-87; 12-26 18:4x) supersedes CHARTER §3’s earlier ban on KL/JSD objectives.

Requirements:
- 2026-12-24 02:20 & 2026-12-27 17:48: Joint dynamic gradual lowering of state and KV as tokens grow; met by SPAQ’s unified per-byte queue over state and KV heads.
- 2026-12-26 02:41, 03:20, 18:4x & G-87: Keep gradient where it works, fix where it fails, keep KL/JSD open (supersedes CHARTER §3); met by combining teacher-KL 1st-order adjoint with 2nd-order Fisher at $\pi^{(s)}$.
- G-57 (2026-12-17 13:1x): Never price from an all-2-bit collapsed base (constrains `question.md`); met by staged trajectory checkpoints $\pi^{(s)}$ referenced to clean teacher $p_0$.
- G-62 (2026-12-17 18:3x) & 2026-12-27 19:33/19:35: No grouping, per-head state and KV units; met (768 state + 64 KV units).
- 2026-12-29 23:41: No token positions or KV blocks; met.
- G-89 (2026-12-18 20:5x) & 2026-12-28 21:44: No benchmark labels/accuracy in score; met (calibration texts only).
- 2026-12-30 05:43: No key-row pruning; met.
- 2026-12-27 02:4x/03:23 & 2026-12-28 08:19/08:28/08:57: State 8/6/4/3/2 with PW (start 8), KV 4/3/2 (start 4), no added forgetting, no hand-set heuristics; met.
- 2026-12-26 20:31 & 2026-12-28 08:5x/15:50: Contribution must remove a measured loss of X rather than mix published parts; met by targeting X’s late low-bit exact-base collapse.
