### 1. Root Cause
Lowering recurrent state bit-width injects per-write quantization distortion that accumulates along each head’s transition propagator and selectively collapses long-lag signal-to-noise ratio (effective memory horizon), which helps maths by flushing stale self-doubt/backtracking loops (+37%, −2,069 tokens) while destroying puzzles by erasing persistent, non-redundant deduced bindings (−49%, +492 tokens, 16% right among ended).

With $M_t = Q_b((I-\Delta_t)M_{t-1} + E_t) = S_t + \epsilon_t^{(b)}$ and propagator $\Phi_{t,s} = \prod_{j=s+1}^{t}(I-\Delta_j)$,
$$M_t = \underbrace{\Phi_{t,t-\tau} E_{t-\tau}}_{\text{old binding}} + \sum_{s=t-\tau+1}^{t} \Phi_{t,s} E_s + \underbrace{\sum_{s=t-\tau}^{t} \Phi_{t,s} \epsilon_s^{(b)}}_{\xi_t^{(b)}}, \qquad \mathrm{SNR}_h(\tau,b) = \frac{\|\Phi_{t,t-\tau}E_{t-\tau}\|}{\|\xi_t^{(b)}\|}.$$
As $b$ drops and time held $\tau$ grows, $\|\xi_t^{(b)}\|$ compounds (matching the $1.45\times$ damage growth at 10K vs. 2K tokens), truncating old content while leaving recent working derivations intact.

**Refutation:** Refuted if instantaneous, non-accumulating read noise of matched per-token KL (no recurrent feedback, no horizon truncation) reproduces the +37/−49 signed split, or if cut maths continuations show no reduction in backtracking/re-verification loops.

---

### 2. Method: Signed Horizon-Utility Scheduling
**Objective:** Maximize probability of a correct answer before the memory wall, $J(\pi) = P(\text{right} \land L(\pi) \le L_{\max}(\pi))$. Dropping unit $u$ from $b$ to $b'$ at step $t$ has **signed** marginal value:
$$V(u, b \to b'; t) = g_{u,b'} - \lambda(y_{1:t})\, r_{u,b'} + \mu_t\, \Delta B(u, b', t),$$
where $r_{u,b'} \ge 0$ is long-lag binding-recall damage, $g_{u,b'} \in \mathbb{R}$ is signed closure-margin gain (positive when shortening rumination without hurting accuracy), and $\mu_t \ge 0$ is the memory shadow price.

**Data & High-SNR Estimation (calibration/synthetic only):** Gradients and fixed-text KL fail ($\le 10^{-4}$ nats/tok) because 99% of tokens are boilerplate and first-order derivatives miss multi-thousand-step $\xi_t^{(b)}$ accumulation. Exploiting near-independence of units, we run $M=64$ randomized 50%-head-subset masks under the real PW codec on two non-benchmark probes and recover per-head $(\hat{r}_{h,b}, \hat{g}_{h,b})$ by ridge regression:
1. *Synthetic long-lag binding probe:* 32–64 entity-attribute chains with 4K–6K distractor tokens, measuring exact log-prob drop on the sparse recall tokens ($\hat{r}_{h,b}$).
2. *Calibration rumination probe:* 32–64 non-benchmark looping CoT prefixes, measuring signed change in remaining length and valid-closure rate ($\hat{g}_{h,b}$).

**Runtime Rule (which, how far, when):**
- *Proactive ($\mu_t = 0$, before memory fills):* Whenever $g_{h,b'} - \lambda r_{h,b'} > 0$, immediately lower beneficial low-$r$ heads to their utility-maximizing width $b'$ once initial problem setup passes ($t_0$); waiting for full memory forfeits both early loop-breaking and freed KV headroom.
- *Reactive ($\mu_t > 0$, memory full):* Lower the remaining state or KV unit minimizing $(\lambda r_{u,b'} - g_{u,b'}) / \Delta B(u, b', t)$. Because $\Delta B(\text{KV}, t) \propto t$ grows while binding heads have high $r$, KV drops before binding-critical state heads.

**By head, by text, and fork contingencies:**
- *Clean head split* (HX1017’s 2-bit heads carry maths gain, others carry puzzle harm): **by head** (fixed $\lambda$, proactive cut on rumination heads, protect binding heads).
- *Partial overlap:* **both**—head profiles rank units/widths while an online text-regime ratio (novel entity writes vs. repeated verification transitions) sets $\lambda(y_{1:t})$.
- *No head split:* **by text**—gate proactive cuts off during novel-binding accumulation and trigger them only on detected stagnation/loops.

---

### 3. Why It Is Ours (Nearest Work)
1. **PM-KVQ** ([arXiv:2505.18610](https://arxiv.org/abs/2505.18610)) & **Downshift** ([arXiv:2612.18060](https://arxiv.org/abs/2612.18060)): Dynamic KV-only precision; assume unsigned harm and cut only reactively when memory fills.
2. **LeapQuant** ([arXiv:2609.38166](https://arxiv.org/abs/2609.38166)): Static 8-bit linear-attention state quantization via local reconstruction error; blind to the signed long-horizon split and cannot co-schedule with growing KV.
3. **Lotfi et al.** ([arXiv:2606.00206](https://arxiv.org/abs/2606.00206)): Links weight quantization to overthinking via KL/entropy and penalizes "wait/but" logits; assumes quantization always lengthens CoT and cannot manage mixed-precision state+KV memory.

Ours is the first **signed, proactive+reactive** joint state/KV precision controller driven by accumulated-horizon subset probing.

---

### 4. Cheapest Next Test & Accuracy Evaluation
- **Test (~2 GPU-h):** Run $M=64$ randomized 50%-subset 2-bit masks on 32 synthetic 4K-lag binding traces + 32 calibration rumination prefixes (~1.5 GPU-h); regress $(\hat{r}_{h,2}, \hat{g}_{h,2})$ and check separation of HX1017’s protected vs. 2-bit heads (~0.5 GPU-h).
- **Prediction:** $\hat{r}_{h,2}$ separates HX1017’s protected vs. 2-bit heads with AUROC $\ge 0.75$ and beats X’s order by $\ge +8$ pts on calibration-fork maths-minus-puzzle balance.
- **Kill number:** AUROC $< 0.60$ **and** $< +5$ pts calibration-fork balance gain $\implies$ kill head-probing, pivot to online text-gated timing.
- **Accuracy test vs. X:** Run full scheduler against X on 200 items $\times$ 2 seeds at memory 0.50 (4K/8K/16K), reporting overall, maths, puzzles, % ended, and accuracy-among-ended.

---

### 5. Expected Gain Over X at Memory 0.50
- **4K: +5.5 pts** (+4 to +7) | **8K: +7.0 pts** (+5 to +9) | **16K: +4.5 pts** (+3 to +6).
- **Basis:** X trails 0.60 by 11.0 / 8.3 / 3.0 pts (32–40% hit the wall), while HX1017 gains +10 to +29 on maths at ~0 puzzle loss and the fork shows +37/−49 leverage. Proactive beneficial cuts pull stuck maths inside the wall (−1K to −2K tokens) while protecting binding heads recovers X’s ~10% puzzle closure loss—peaking at 8K and tapering at 16K where KV dominates bytes.
- **Confidence:** **60%**. **Weakest point:** Transfer from synthetic binding/rumination probes to real benchmark heads if gain and harm overlap heavily across the same heads.
