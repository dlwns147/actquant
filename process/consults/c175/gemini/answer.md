1. **One unified rule (single state+KV queue).**
Measure label-free first-order log-prob damage $D_u^{\phi}(b)$ for every unit $u \in \text{State} \cup \text{KV}$ in two unlabeled replay phases $\phi \in \{\text{think}, \text{ans}\}$ (split at the model's native `</think>` token), plus median unlabeled answer length $\hat{R}_{\text{ans}}$. Under cap $M$ and horizon $T$, solve one greedy queue:
$$\min_{\{b_u\}} \sum_{u} D_u^{\phi}(b_u) \quad \text{s.t.} \quad \sum_{u} B_u(b_u, t_{\phi}) \le M,$$
ranking all state and KV transitions by $\Delta D_u^{\phi}(b \to b') / \Delta B_u(b \to b', t_{\phi})$.
- **Thinking ($\phi=\text{think}$, from $t=0$):** Set $t_{\text{think}} = T$ (proactive horizon reservation). Every state head whose price falls below the horizon KV threshold starts at 2 bit immediately—removing the label-selected half-life $\ge 32$ filter.
- **Rise ($\phi=\text{ans}$, at `</think>`):** Re-solve the same queue immediately with $D_u^{\text{ans}}$ and $t_{\text{ans}} = t_{\text{cur}} + \hat{R}_{\text{ans}}$. Early `</think>` frees reserved KV headroom, and $D_u^{\text{ans}}$ sets *which* heads rise, *to what width*, and *which* KV/state units pay—removing both the hand-set 6-bit target and 128-token delay.
- **Undetermined part:** No offline label-free score predicts CoT shortening, so proactive $t_{\text{think}}=T$ cannot be derived from length prediction. A hard reviewer should accept it because it uses zero labels, zero head filtering, and is the exact static-unit allocation implied by worst-case KV growth under cap $M$.

2. **Why 2 bit shortens thinking (and 3 bit mostly does not); relation to 2611.40077.**
- **Most likely cause:** The 2-bit quantizer's **4.7%/write content loss** (vs. 0.14% at 3 bit), which caps every slow head's effective half-life at $\ln 2 / 0.047 \approx 14$ tokens. This breaks long-range verification/doubt loops in maths while corrupting multi-line grid/JSON state in puzzles until heads rise after `</think>`.
- **Check on existing run types:** On matched prefixes (`X`, `XF3`, `XW`), decompose state error into parallel shrinkage $(1-\alpha)S_t$ versus orthogonal dither noise $\epsilon_t$, and correlate each with the `</think>` logit margin and backtracking-token ("Wait"/"Alternatively") rate.
- **Just faster forgetting (2611.40077)?** Likely mostly yes for the *shortening*. It **is** only faster forgetting if deterministic 2-bit (dither off, same shrinkage) shortens equally and fast heads (native half-life $\ll 14$ tokens, where 4.7%/write is negligible) do not shorten; it is **not** if fast heads still drive the calibration gain (+14 maths) or removing dither kills the shortening.

3. **Two simplest rivals (8K, .60 forecast: total, maths | puzzles).**
- **Faster-forgetting toggle (2611.40077) + X:** Multiply state decay $g$ by $0.953$ during `<think>`, restore at `</think>`, normal X queue. Tests whether quantization adds anything over decay scaling. Forecast: **90.5 (91 | 90)**.
- **Uniform phase toggle + PM-KVQ:** All state heads at 2 bit during `<think>`, 6 bit after `</think>`, KV via PM-KVQ (no replay pricing or joint queue). Tests whether the unified queue matters. Forecast: **83.5 (86 | 81)**.

4. **Next single experiment ($\le 4$ GPU-hours).**
Run the label-free single-queue rule (`XR-Auto`: no half-life filter, immediate re-solve at `</think>` using $D_u^{\text{ans}}$ and $t_{\text{ans}}$) on 400 whole texts from token 1 at 8K cap .60 and .50 (~3.5 GPU-hours total, including $D_u^{\text{ans}}$ replay pricing).
- **Kill number:** $<85.0\%$ total or $<84\%$ puzzles at 8K .60, or $<82.0\%$ total at 8K .50.
- **Forecast:** 8K .60 **91.0 (92 | 90)**; 8K .50 **88.5 (91 | 86)**.

5. **Two-sentence claim if it succeeds.**
Under a fixed memory cap for hybrid attention–SSM models, proactively placing queue-cheap state heads at 2 bit for horizon-reserved KV headroom during reasoning—and re-solving the same unified queue with answer-phase sensitivities at `</think>`—shortens overlong thinking via 2-bit's implicit decay while restoring precision for exact answer generation. On Qwen3.5-4B at 8K context, this label-free single-queue reallocation reaches ~91% at 0.60 cap and ~88.5% at 0.50 cap, outperforming both reactive joint quantization and every fixed state width by over 12 points.
