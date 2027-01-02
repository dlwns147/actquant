**1. Is it the end?**
No—gradient and KL are near the end only for **bit-only ordering inside the local-closeness family**, not for contribution 1 overall.

- **Shown to have little or no room:** At cap `.60`, uncut minus method is `-1.2 [-4.1, 1.8]` points, leaving no real gap to recover. At `.50`, every bit-only order ends with all KV heads and 617–674 of 768 state heads at 2 bit, and an item-by-item oracle over four saved sensible orders (where GGA+PW and squared-gradient price correlate at `0.97–0.99`) adds only `+0.75 [0.12, 1.50]` points. Six non-closeness proxies are already dead.
- **Not shown (room still open):** First, the `+0.75` ceiling only bounds four nearly collinear orders. Away from the queue, 192 heads at 3 bit span `67.5` points (`81.9%` vs. `14.4%`) where squared-gradient correlates at `0.05`, and lowering 98 format/field-name heads costs `36.5` puzzle points—while `94–151` state heads survive above 2 bit at `.50`. Second, once per-head write rules enter at equal bytes, KL actively fails: `once-in-9` has `0.38×` the KL of `every-write` yet loses `7` points at 8K `.50`.

**2. One score: Long-Dependency Margin Erosion per Byte**
On unlabelled long texts $x=(x_1,\dots,x_T)$, run the unquantized model with full context $x_{<t}$ and a short window $x_{t-W:t-1}$ ($W=128$) to find the **long-dependency token set** $\mathcal{K}=\{t:\log p_{\text{base}}(x_t\mid x_{<t})-\log p_{\text{base}}(x_t\mid x_{t-W:t-1})>\tau\}$ (e.g., top 5% of tokens—copied field names, schema keys, earlier entities, counter values—with no labels and no ending counts).

For any single candidate step $s=(h,c\to c')$—dropping one state head's bits (or changing its `(bits, write rule)`) or dropping one KV head's bits—compute:
$$S(s)=\frac{1}{\Delta B(s)}\cdot\frac{1}{|\mathcal{K}|}\sum_{t\in\mathcal{K}}\min\!\left(1,\max\!\left(0,\;1-\frac{m_t^{(s)}}{m_t^{\text{base}}+\epsilon}\right)\right)$$
where $y_t^*=\arg\max_v z_t^{\text{base}}(v)$ is the base greedy token, $m_t^{\text{base}}=z_t^{\text{base}}(y_t^*)-\max_{v\neq y_t^*}z_t^{\text{base}}(v)$ is its top-1 logit margin, $m_t^{(s)}$ is the same margin after applying only step $s$, $\epsilon=10^{-4}$, and $\Delta B(s)>0$ is the bytes freed by step $s$ (fixed state bytes for a state head; sequence-length-dependent cache bytes for a KV head). Lower $S(s)$ goes down next. Both state and KV steps are ranked in **one unit**: fractional top-1 decision-margin loss on long-dependency tokens per byte saved.

**Why KL and gradients disagree (two head types):**
1. *Sparse format/field-name or copy heads (like the 98 step-225 heads) vs. early-layer local-mixing heads (layers 0–5):* Local-mixing heads slightly perturb almost every prose token (high average KL and gradient) without flipping distant memory tokens; sparse copy heads are silent on 95%+ of prose (tiny average KL/gradient) yet collapse $m_t^{(s)}\le 0$ on $\mathcal{K}$.
2. *Long-horizon state heads under sparse write rules (`once-in-9`) vs. fast-decay local state heads:* Average KL is diluted by locally predictable tokens (`0.38×` KL for `once-in-9`), whereas $\mathcal{K}$ isolates tokens that strictly require distant writes.

**3. Nearest published score**
**LongPPL** (Fang et al., *What is Wrong with Perplexity for Long-context Language Modeling?*, [arXiv:2410.23771](https://arxiv.org/abs/2410.23771)) defines the same Long-Short Difference to select key long-dependency tokens without labels. It lacks: (a) per-head, per-step byte normalization $\Delta B(s)$ for a compression queue, (b) unified pricing across recurrent state heads, KV heads, and write rules, and (c) top-1 decision-margin sensitivity instead of average cross-entropy.

**4. Cheapest kill test and gain ceiling**
- **File-first gate (zero new inference):** Check where the 98 step-225 heads already sit in the saved gradient/KL queues. If $\ge 80$ of those 98 already finish above 2 bit at `.50`, **bit-only ordering cannot reach `>3` points** (the `+0.75` oracle gap stands, and only joint `(bits, write rule)` remains).
- **Cheapest run kill test:** Score the 8 existing 192-head 3-bit sets and `once-in-9` vs. `every-write` with $S(s)$ on unlabelled calibration traces. Kill if Spearman $\rho \le 0.905$ on the 8 sets, or if $S(\text{once-in-9}) \le S(\text{every-write})$.
- **Why gain can exceed 3 points (or 1.9 counter lines):** If gradient/KL drops a large fraction of the 98 format/field-name heads (`36.5`-point pool), protecting them inside the `94–151` surviving `.50` slots can recover `3–8+` points. Independently, fixing KL's `7`-point write-rule misordering in joint `(bits, write rule)` selection directly targets `3–6` points at 8K `.50`.
