**1. The harm**
Quantizing a head corrupts recurrent or KV memory so $q_t$ shifts off $p_t$—smearing confident tokens ($\Delta H>0$, thinking table), overconfidently drifting at branch points ($\Delta H<0$, W's cancellation), or dropping a long-range structural cue (W's comma)—raising the chance a rollout leaves the uncut support before ending.
*Refutation:* a cut with low whole-text divergence that still breaks accuracy (via rollout feedback absent on teacher-forced replay), or equal-divergence cuts where one only swaps equivalent tokens and stays accurate.

**2. The price**
Sum per-token **reverse KL** over the whole text (thinking + answer):
$$P(y_{1:T}) = \sum_{t=1}^{T} D_{\mathrm{KL}}(q_t \| p_t) = \sum_{t=1}^{T} \sum_v q_t(v)\log\frac{q_t(v)}{p_t(v)}.$$
Threshold-free and $\ge 0$ (no cancellation; catches equal-entropy swaps). Unlike forward KL (table row 1, which over-penalizes W's $p<0.5$ sharpening), reverse KL is mild when $q_t$ sharpens inside $p_t$'s support but penalizes mass placed on $p_t$-forbidden tokens via $-\log p_t(v)$—catching both $p\ge .999$ leaks and W's comma (`}` where $p_t\ll 1$).
*Why this sum:* by the chain rule, $\sum_t D_{\mathrm{KL}}(q_t\|p_t)=D_{\mathrm{KL}}(Q\|P)$ is the unique $f$-divergence additive under autoregressive composition; survival decays as $e^{-\sum_t d_t}$, so a mean dilutes one fatal comma by $1/T$, while the sum preserves it and scales with length.
*Order:* **A < G < W < Q < P < V ≈ D2 < F < C2** (W between G and Q, worsening into harmful at 16K).

**3. Per-head pricing ($\le$ 12 GPU-hours)**
First-order adjoints miss $O(\epsilon^2)$ rounding; second-order adjoints over 24 recurrent layers $\times$ 6K tokens are prohibitive and miss 2-bit bias; single-head replays give only 3–4 texts/item and risk the bf16 floor.
Use **random-subset replays + monotone NNLS**: ~8,000 rows (~10 GPU-hours at 6K whole texts) across ~32 whole calibration texts, each row cutting $K\approx 16$ mixed state+KV heads at random widths (uncut row in-batch), fitting 3,200 prices under $0\le c_{h,6}\le c_{h,4}\le c_{h,3}\le c_{h,2}$ ($c_{h,3}\le c_{h,2}$ for KV). Rank state and KV in one queue by marginal nats per byte saved ($\Delta P/\Delta B$).
*Noise:* ~15–25% relative SE on dear/medium heads (~10% pooled), small against the $100\times$ cheap-to-dear spread.
*Additivity (~2 GPU-hours):* replay 20 held-out groups (16–384 heads, mixed state+KV, plus the 9 cuts); check $P(S)/\sum_{h\in S}\hat{c}_{h,w_h}\in[0.75,1.35]$ and Spearman $\rho\ge 0.90$.

**4. When to cut**
Cut **when memory fills ($t_0=t_{\text{full}}$)**, never at $t_0=0$. With harm $H(t_0,T)=\sum_{t=t_0}^T d_t(t-t_0)$ ($d_t\ge 0$, non-decreasing in post-cut age $t-t_0$), cutting at $0$ frees no needed memory before $t_{\text{full}}$ while strictly raising expected harm by $\mathbb{E}_T[\sum_{t<t_{\text{full}}\wedge T} d_t(t)+\mathbf{1}_{T\ge t_{\text{full}}}\sum_{t=t_{\text{full}}}^T(d_t(t)-d_t(t-t_{\text{full}}))]>0$: you forfeit zero-harm completion on short texts ($T<t_{\text{full}}$) and shorter state-error accumulation on long ones. Quantize in-place at $t_{\text{full}}$ by ascending $\Delta P/\Delta B$.

**5. Decisive pre-accuracy test & nearest papers**
Replay the 9 cuts + 2 unseen mixed cuts on **60 fresh uncut-generated whole texts** (30 held-out calibration puzzles outside the 91/61 sets + 30 unseen long math/code/structured texts; no labels), plus the 20-group additivity check.
*Kill numbers:* fail if $P(W)\ge P(Q)$, $P(W)\le P(G)$, 9-cut $\rho<0.85$, or group additivity $\rho<0.85$ / ratio outside $[0.7,1.4]$.
*Forecast:* $\rho\approx 0.93\text{--}0.97$ (**A < G < W < Q < P < V ≈ D2 < F < C2**); W's comma adds ~2.2–3.5 nats vs G's ~0.1; additivity $\rho\approx 0.92$ (ratio ~1.1–1.25 at 160+ heads).
*Nearest papers:* [PM-KVQ](https://arxiv.org/abs/2505.18610), [GGA+PW](https://arxiv.org/abs/2610.39931), [arXiv:2611.38968](https://arxiv.org/abs/2611.38968), [KVQuant](https://arxiv.org/abs/2401.18079), [HAWQ-V2](https://arxiv.org/abs/1911.03852).
