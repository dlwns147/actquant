### 1. Root Cause
Lowering fast heads perturbs short-horizon rumination loops without erasing long-range working memory—helping both tasks finish—whereas lowering slow heads collapses their retention horizon, breaking maths overthinking while destroying stored puzzle constraints.

$$M_{h,t} = (1-\lambda_h-\delta_b)M_{h,t-1} + E_{h,t} + \epsilon_{h,t}, \qquad \frac{\Delta\tau_h}{\tau_h} = -\frac{\delta_b}{\lambda_h+\delta_b}, \qquad \mathrm{Var}_{\text{read}} \propto \frac{\sigma_{h,b}^2}{2(\lambda_h+\delta_b)}$$

For fast heads ($\lambda_h \gg \delta_b$), $\tau_h$ barely shrinks ($5.6\to 4.1$ tokens at 2 bit), preserving long-range facts while write perturbation $\epsilon_{h,t}$ escapes low-entropy self-check loops. For slow heads ($\lambda_h \ll \delta_b$), $\tau_h$ collapses ($72\to 13$ tokens), erasing deduced puzzle facts while pruning dead-end maths branches.

**Refutation measurement:** On calibration forks (`fL`), compare 2-bit fast heads against 8-bit fast heads with (a) matched zero-mean noise $\sigma_{h,2}^2$ (no extra $\delta_2$) and (b) pure contraction $(1-\delta_2)$ (no noise). If matched noise yields $\Delta\mathrm{Acc}\le 0$ on both tasks while pure contraction reproduces `fL`, the perturbation-escape mechanism is refuted.

---

### 2. Method: Closed-Loop Signed-Value Queue (CL-SVQ)
**Quantity & calibration:** On balanced calibration prefixes (train maths + generated puzzles, never benchmark items), run paired free-generation forks measuring **signed task-balanced accuracy** $\Delta A = \frac{1}{2}(\Delta\mathrm{Acc}_{\text{math}}+\Delta\mathrm{Acc}_{\text{puz}})$ (never "ended" alone).

**Single-head valuation:** Order the 768 state heads by intrinsic half-life $\tau_h=\ln 2/\lambda_h$ (8-bit replay, 16 calibration texts). For each $b\in\{6,4,3,2\}$, run a dyadic tree of paired forks along $\tau_h$, splitting bin $G$ into halves $(G_L,G_R)$ only when $|\hat{\Delta A}_L-\hat{\Delta A}_R|>\sqrt{\hat s_L^2+\hat s_R^2}$ (no hand-set threshold), with empirical-Bayes shrinkage $\tilde{\Delta A}(G,b)=\max\!\big(0,1-\hat s^2/\hat{\Delta A}^2\big)\hat{\Delta A}$. Run paired forks for KV ($4\to 3,2$) in the same accuracy currency. Disaggregate each terminal bin $G$ to single units $u\in G$ (one state head or one KV head's K/V):

$$v_u(b\to b') = \tilde{\Delta A}(G,b\to b')\,\frac{w_u}{\sum_{j\in G}w_j}, \qquad w_u = \begin{cases} 1 & \tilde{\Delta A}>0,\\ g_u(b\to b') & \tilde{\Delta A}\le 0, \end{cases}$$

where $g_u$ is X's existing first-order gradient cost.

**Unified queue & timing:** At token $t$ (length $L_t$), compute marginal value per freed byte on each unit's upper concave hull:

$$q_u(b\to b';t) = \frac{v_u(b\to b')}{\Delta B_u(b\to b';t)},$$

with constant $\Delta B_{\text{state}}$ and growing $\Delta B_{\text{KV}}(t)\propto L_t$. **Cut every $q_u>0$ immediately at $t=0$** (mathematical zero threshold); for $q_u\le 0$, wait until memory is full and greedily cut $\arg\max_u q_u(t)$.

**Why more than decay-weighted bit allocation:** $\tau_h$ is only a stratification axis giving paired forks statistical power—not a heuristic cost weight. Unlike static unsigned decay-weighting, CL-SVQ discovers *positive* cuts taken at $t=0$ and schedules slow state heads against growing KV in one closed-loop accuracy currency.

---

### 3. Is It Ours?
Nearest work:
1. **DAMP** ([arXiv:2608.27513](https://arxiv.org/abs/2608.27513)) & **STEPQuant** ([arXiv:2609.38169](https://arxiv.org/abs/2609.38169)): static, unsigned decay-aware state quantization; cannot take beneficial $t=0$ cuts or schedule KV dynamically.
2. **PM-KVQ** ([arXiv:2505.18610](https://arxiv.org/abs/2505.18610)): reactive, unsigned KV-only progressive quantization; no recurrent state or retention cliff.
3. **Shapley mixed-precision** ([arXiv:2508.03002](https://arxiv.org/abs/2508.03002)): static signed valuation; no online length-dependent state-vs-KV queue.

**Honesty:** The method problem (signed closed-loop state+KV scheduling) is genuine, but the claim is **thin if** early fast-head cuts beat X's mid-run cuts by $<2$ pts or prove specific to Qwen3.5-4B's overthinking.

---

### 4. Forecast & Tests
- **55-head fork forecast:** Partial concentration—protecting the 55 puzzle-identified slow heads beats 55 $\tau_h$-matched slow heads by **+15 to +25 pts** on puzzles (~30–40% vs ~10–15%), still below 52% unlowered.
- **First test ($\le 3$ GPU-h, calibration items):** 4-quartile $\tau_h$ paired fork (2/3 bit) + KV 2-bit fork + 8-bit matched-noise ablation on $Q_1\cup Q_2$ (100 calibration prefixes: 50 maths, 50 puzzles). **Prediction:** $Q_1,Q_2$ at 2 bit yield $\Delta A>+8$ pts ($\Delta\mathrm{Acc}_{\text{puz}}>0$); $Q_4$ at 2 bit yields $\Delta\mathrm{Acc}_{\text{puz}}<-25$ pts. **Kill number:** if no $\tau_h$-bin gives $\Delta A>+3.0$ pts with $\Delta\mathrm{Acc}_{\text{puz}}\ge 0$, kill immediate cuts.
- **Accuracy test vs X at .50:** 200 items $\times$ 2 seeds at 4K/8K/16K, plus owed controls: **CL-SVQ-wait** (forced to wait for full memory) and **random-early** (421 random heads at $t=0$).

---

### 5. Expected Gain Over X at .50
- **4K: +3.0 to +5.0 pts; 8K: +2.0 to +4.0 pts; 16K: +1.0 to +2.5 pts.**
- **Source:** (a) cutting $v_u>0$ fast heads at $t=0$ rather than .36/.47/.56 shortens overthinking trajectories before the .50 wall; (b) pricing slow heads by their closed-loop cliff puts KV cuts ahead of the slowest puzzle heads late (.85–.93).
- **Confidence:** Medium (55–65%) at 4K–8K; Low–Medium (40%) at 16K.
- **Weakest point:** X's mid-run fast-head cuts may already capture most trajectory shortening, and if puzzle harm concentrates in a non-$\tau_h$ head subset, $\tau_h$-binning alone will under-protect it.
