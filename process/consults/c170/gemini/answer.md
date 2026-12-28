1. **ROOT CAUSE**
X uses $\frac{1}{2}\max(g^\top\delta)^2$ over 2k-token replays, assuming local, uncoupled, quadratic scaling ($\propto 4^{-b}$). Three properties of the recurrent write law and read-out break this:
- **4-bit far too cheap (in-loop write drift):** Rounding at every write stalls or biases updates smaller than $\Delta/2$ over thousands of tokens. Even 4-bit ruins sensitive heads (Q 98x4: FK 214, RK 520; L 768x4: FK 800, -62 acc), which 2k-token linearization misses.
- **2-bit of dear heads far too dear (read-out saturation):** Output gating, norms, and logit softmax bound any single head's damage. Once corrupted, KL saturates (J 192x3 to Z 192x2: RK +19%, acc -5), while $\delta^2$ jumps 15.8x, putting 68-74% of X on 5 outlier heads (hence $x^{0.25}$ lifts unseen Spearman from .05 to .67).
- **Layers 0-5 vs 18-23 at equal bytes (downstream cascade):** Despite similar half-lives, early-layer state drift corrupts hidden states fed into all later recurrent states and attention KVs (U: FK 447, RK 1217, -67 acc). Layers 18-23 add to a near-final residual stream with no downstream states to corrupt (Y: FK 15, RK 15, +.6). X separates them by only 7.2x, drowned by its 2-bit outlier blowup.

*Refutation test (<0.25 GPU-h, 1 batch on 1 GPU, 141 texts):* Compare 3 rows against uncut in one batch: Q (98x4) with **read-only** 4-bit quantization (no in-loop write rounding), Q in-loop 4-bit, and Z's top-5 X heads alone at 2-bit. Refuted if read-only Q yields >70% of in-loop Q's FK (disproving write drift) or Z's top-5 yield >40% of Z's FK=321 (disproving read-out saturation).

2. **METHOD**
*Decision rule at memory-full:* For each unit $i$ at width $w$, form the lower convex hull of widths $w'<w$ in (bytes saved, marginal RK) space—skipping dominated widths like 4-bit—and greedily take the step minimizing $\frac{c_{i,w'}-c_{i,w}}{b_{i,w}(L)-b_{i,w'}(L)}$. Fixed state bytes and length-growing KV bytes $b(L)$ share one currency: nats per freed byte.

*Additivity and saturation:* Prices are **not** additive from zero. Cutting all heads at 4-bit is super-additive (T 384x4 to L 768x4: 2x heads gives 2.37x FK, 2.48x RK). Random 2-bit cuts are near-additive from 48 to 96 (S to K: 2.03x FK, 1.78x RK) then sub-additive at 192 (Z: 1.77x FK, 1.56x RK). Width curves saturate sharply: P vs Q (98x3 vs 98x4) adds only +17% FK, +5% RK; J vs Z adds +19% RK. Thus prices must be measured as **operating-point marginal RK** under partial cuts, not isolated cuts.

*Measurement ($\le 12$ GPU-h, ~55 card-batches = 5,170 cut rows, uncut in every batch):* Isolated cuts (~1-3 nats/head) sit below the bf16 floor. Use two-stage **pooled randomized perturbations** (~200 units cut/row -> RK 200-500 nats) on ~8 self-generated 7k-token texts:
- Stage 1 (6 GPU-h, ~2,600 rows): random `{uncut, 2-bit}` masks over all 832 units; non-negative ridge/LASSO separates ~500 cheap units from ~300 sensitive ones.
- Stage 2 (6 GPU-h, ~2,570 rows): random `{6, 4, 3, 2}`-bit masks on the ~300 sensitive state heads + 64 KV units (monotonic non-negative fit), pooling cheap units into coarse curves.

3. **NEW AGAINST LOOPKV + PM-KVQ + GGA+PW**
Because in-loop write-rounding and read-out saturation break both squared-gradient pricing (GGA+PW, Spearman .05) and isolated single-unit KL (LoopKV, drowned by the bf16 noise floor and missing multi-head compounding), we estimate operating-point marginal self-rollout RK via pooled randomized perturbations and step along each unit's lower-convex-hull nats-per-freed-byte to trade off fixed-size state heads against length-growing KV units as memory fills.

4. **CHEAPEST DECISIVE TEST (<2 GPU-h, no accuracy)**
Run 6 batches (1.3 GPU-h, 564 cut rows) of random 2/3-bit masks over the 768 state heads on 6 texts, fit non-negative LASSO for per-head RK, and build $P_{\text{new}}$ at X's .50-cap bytes. Compare $P_{\text{new}}$ vs $P_X$ in the same batch on the 141 texts (2 batches, 0.45 GPU-h; total 1.75 GPU-h).
- *Kill:* Fail to cut both FK and RK by $\ge 25\%$ vs $P_X$ at equal bytes.
- *Forecast:* $P_{\text{new}}$ differs on >35% of heads (keeping 60-90 more layers 0-5 heads at 8-bit, dropping layers 18-23/fast heads to 2-bit, skipping dominated 4-bit), cutting RK 40-60% and FK 35-55%.
- *Accuracy test:* Run online state+KV $P_{\text{new}}$ vs $P_X$ at .50 and .60 caps on the 160 puzzles and N8; pass requires $\ge +5$ pts over X at .50 and $\ge +3$ pts at .60.
