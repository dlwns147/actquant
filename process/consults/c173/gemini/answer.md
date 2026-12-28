**Self-correction from Round 1:** Check A refutes given-text `p(</think>)` hazard (invalidating Opus's, Fable's, and my ESQ's $\hat{T}_t$ estimator), and Check D closes given-text price learning.

**1. Is C an acceptable basis?**
Conceptually, C (share that ends $\times$ final-answer agreement with the uncut model) follows from "finish within memory as the uncut model would" without ground-truth labels. Practically, it is **not** an acceptable basis for a method here: (i) because benchmark items are filtered to ones the original solves, uncut agreement is accuracy under another name; (ii) only 26/100 maths items end uncut, so C extrapolates agreement from the easiest 26% to the 74% that never ended; and (iii) it scores whole free rollouts (~0.4 GPU-h/plan), not single units or moments. Nearest published work: sequence-level self-distillation (Kim & Rush 2016) and self-consistency (Wang et al. 2022).

**2. Turning C into a unit/moment decision.**
C cannot price single units in a joint state+KV queue without fitting noise: single-head free-text perturbations have near-zero SNR across ~784 units and would cost hundreds of GPU-hours. The only low-variance estimator coarsens state heads into $K \approx 4\text{--}8$ decay-sorted buckets (plus KV) and measures bucket-level $\Delta C_k$ via paired free rollouts (cost: $K \times 0.4 \approx 2\text{--}3$ GPU-h). Even then, this yields a static offline schedule, does not unify state and KV in one queue, and **cannot keep long puzzles**: C is observed only after generation ends, offering no online signal to distinguish maths rumination from exact long-puzzle tracking (where XW loses 16–22 points).

**3. Explaining and predicting B before free text.**
At **unsure tokens** ($p_0(x_t) < 0.5$, small top-1/top-2 logit margins at step boundaries and verification forks like "Wait" vs. concluding), 2-bit rounding on slow heads zeroes weak competing deliberation signals, widening the top logit margin and **lowering entropy** (`-.075`). In free text, sharper branch choices compound: once the right answer is on the page (~80% of items), the model commits instead of re-checking and reaches `</think>`. Harmful cuts (C) inject diffuse noise that shrinks margins and raises entropy everywhere, causing wandering rather than closure. At **sure tokens** ($p_0 \in [0.9, 0.99]$, grid cells, JSON commas), W's `+.083` entropy rise corrupts exact copying, breaking puzzles.

One quantity, checkable on the replays on file:
$$\Delta H_{\text{unsure}}(a) = \frac{1}{|U|} \sum_{t \in U} \big(H_a(t) - H_0(t)\big), \qquad U = \{t : p_0(x_t) < 0.5\}$$
Arms with $\Delta H_{\text{unsure}}(a) < 0$ (W, D) shorten free text; arms with $\Delta H_{\text{unsure}}(a) > 0$ (C, harmful cuts) do not.

**4. Cheapest decisive test (0 GPU-hours), then STOP.**
Compute $\Delta H_{\text{unsure}}(a)$ across all 10 arms on the replays already on file and correlate with free-text close rate.
- **Kill:** Spearman $|\rho| < 0.7$ on maths, or C is as negative as W/D.
- **Forecast:** $\rho \approx -0.85$ on maths (only W and D clearly negative). Even if confirmed, **no further GPU run in this setting is warranted**: monotonic bits-only lowering cannot preserve puzzles once slow heads are cut.

**5. STOP here. Setting changes ranked by chance of a real method contribution:**
1. **(b) Memory shared between texts:** Strongest genuine state+KV coupling; one long text's growing KV directly starves others, yielding a clean, label-free online allocation problem with real headroom beyond single-text overthinking.
2. **(a) Token position as a unit:** Directly attacks the 71–95% KV damage wall; hybrid state retention uniquely determines which KV positions are redundant versus irreplaceable.
3. **(c) Widths that may also go up again:** Fixes XW's puzzle loss (restore 8-bit for answer/JSON writes at $O(1)$ bytes), but still relies on curbing overthinking (close to 2611.40077) and needs a phase trigger.
4. **(d) Finish X on a second model with measured peak memory:** No new method, though the safest fallback to ship X's already strong baseline.
