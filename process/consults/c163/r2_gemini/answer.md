**1. Proposals A–E**
- **A:** Strongest: frames reach $P(T\le L^*)$ and flags ~1,400 tokens of non-code floor overhead. Fatal flaw: contradicted by the on-file -17 pt per-head hazard-gradient failure; early closing probability (~0.03) makes $a_{u,w}$ and RLS $\hat z$ uncomputable noise.
- **B:** Strongest: uses a goal-derived calibration answer probe ($\int p_d(t)\,dt$) rather than non-ending, with one timing lever ($B-d$). Fatal flaw: cutting with free memory ($d>0$) reads as excluded "added forgetting", answer availability need not shorten text, and NOT SIGNED collapses it to X.
- **C:** Strongest: derives the exact byte-vs-length trade-off at action level (state vs KV), avoiding failed per-head hazard gradients. Fatal flaw: not computable (no label-free online sign signal), borders on a non-ending heuristic, and dies if NOT SIGNED.
- **D:** Strongest: uniquely moves the .50 wall (+384 tokens via the 1.62 MB queue), explains V’s crash via multiplicative $(b,q)$ coupling under KV-forced bit drops, and survives NOT SIGNED. Fatal flaw: ceiling-capped (~1.5 pts at 16K), ignores signed task effects, and its $\Delta_8^2/q\approx 0$ assumption clashes with V’s puzzles lagging *before* the first bit cut.
- **E:** Strongest: replaces the ~0.03 hazard with a dense remaining-length probe priced via KV rate $k(t)$. Fatal flaw: wrong step—one-token $\nabla_{S_u}\ell$ cannot predict closed-loop length shifts (mirroring the -17 pt hazard failure), risks non-ending heuristic rejection, and cannot move the .50 wall.

**2. Root Cause**
X prices irreversible cuts by myopic, symmetric, 2K-token squared distortion at current precision, missing how coupled $(b,q)$ error and (if SIGNED) signed span drift accumulate over the KV-limited horizon $T-t_0$ to shift the wall margin $L(\pi)-T(\pi)$:
$$\Delta\text{Margin}(u,t_0)=\frac{\Delta B_u^{\text{floor}}}{\rho_2}-\sum_{\tau=t_0}^{T}\!\Big[c_1\langle g_u,\mu_u(\tau)\rangle+c_2\frac{\sigma_u^2(b_u(\tau),q)}{q}\frac{1-\gamma_u^{2(T-\tau)}}{1-\gamma_u^2}\Big].$$
**Changed from Round 1:** dropped per-head hazard/probe gradients (killed by the -17 pt failure and ~0.03 early hazard) and made D’s trajectory-coupled $(b,q)$ accumulation the core, keeping signed reach only as a FORK-gated action-level layer.

**3. Solution**
**Trajectory-Coupled $(b,q)$ Bellman Scheduling (D), plus FORK-gated Action-Level Priority (B/C):**
- **Computed (calibration):** per-head $(\gamma_h,g_h,\sigma_h^2(b,q))$ on the $5\times 4$ grid (67 KB); if SIGNED, a 5 KB prompt linear regressor trained on calibration answer-probe $\int_0^{L^*} p_{\text{ans}}(t)\,dt$ choosing state-first vs KV-first.
- **Acts:** once at prompt end (if SIGNED); at every memory-full $t$, score $q\!\to\!q'$ by closed-form Bellman cost $J_h$ integrated along future KV-forced $b_h(\tau)$ (plus bit and flat KV cuts $d_j H$), cutting $\arg\min J/\Delta B$—deferring queue cuts until $b$ is low and $H$ is small to reclaim 1.62 MB (+384 tokens).
- **Cost:** 72 KB, <0.1% FLOPs, zero extra memory. **If NOT SIGNED:** pure **D**.

**4. Test Order ($\le 4$ GPU-h)**
1. **0 GPU-h (FORK + V logs):** Read FORK; check V logs for whether early $q\to 0$ cuts on slow-decay heads at $b=8$ caused pre-cut puzzle lag. *Kill:* NOT SIGNED drops signed layer; no $b=8$ queue effect kills D’s pre-cut account. *Pred:* weakly SIGNED; slow-head $b=8$ queue cuts explain V.
2. **0.5 GPU-h (Calibration grid):** Fit $(\gamma_h,\sigma_h^2(b,q))$. *Kill:* $(b,q)$ interaction <1.5×. *Pred:* >4× interaction plus non-zero $b=8, q=0$ error on slow heads.
3. **2.0 GPU-h (Pure D vs X/V, 4K & 16K .50, 200×1):** *Kill:* 16K pre-wall puzzles >X+100 tok, or gain <+2.0 (4K) / <+0.5 (16K). *Pred:* puzzles ±30 tok; +4.0 (4K), +1.5 (16K).
4. **1.5 GPU-h (If SIGNED: D + action oracle/selector, 4K .50, 100×1):** *Kill:* oracle <+2.5 or selector <+1.5 over D. *Pred:* +4 / +2.

**5. Conference Readiness**
Borderline main-track. Trajectory-coupled $(b,q)$ Bellman scheduling under a growing KV cache is a clean, non-heuristic problem unique to hybrid recurrent+KV models, but 16K gains are ceiling-capped (~1.5 pts) by the 1.62 MB queue. Missing: a second hybrid model, measured throughput, and a larger 16K floor lever (exact window or 2-bit scales).

**6. Confidence**
**55%.**
