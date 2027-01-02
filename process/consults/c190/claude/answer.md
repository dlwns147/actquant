## Is there room left for contribution 1?

I read only `PROMPT.md`, as you asked. I did not open the facts files, the survey files, `results.jsonl` or `RESEARCH.md`, so every number below is quoted from the prompt and none was checked against the data.

**1. Is it the end?**

Two parts of "no room" are shown:
- **At .60 the order cannot matter.** Nothing was lowered, so any order gives −1.2 [−4.1, 1.8].
- **At .50 every order ends in the same place.** The order only decides what is low on the way there.

One part is only shown for scores that measure how close the outputs stay. GGA+PW, our gradient price and KL rank heads almost alike (.97 to .99). The best of the four saved orders gains +0.75, and even the top of its interval (1.5) is under 3 points. So in that family, head order under a fixed write rule is finished.

What is not shown is that every other score fails. The six scores tried outside closeness failed for their own reasons: they tracked only when a text ends, or they did not carry over to free text. None of them measured a zero. Two results show signal that closeness misses:
- KL scores one write rule in nine at .38 of the usual cost, yet that rule loses 7 points.
- The gradient price orders the eight 192-head sets at .05, while KL manages .905.

So gradient and KL are not the last word. But the room left is in how error grows over time and in the write rule, not in head order as such.

**2. One score: projected growth of a head's own error**

It measures whether a head's quantization error stays bounded or keeps growing as the text goes on. It is computed on unlabelled text by running that one head's recursion with and without its code.

- **State head h, moving from b to b′ bits under write rule w.** Run exact S_t = g_t(I − β_t k_t k_tᵀ)S_{t−1} + β_t k_t v_tᵀ and the same update quantized with Q_{b′,w}. Let E_t be the gap between the two.
- **Read error:** r_t = ‖W_{o,h} E_tᵀ q_t‖², where W_{o,h} is the head's slice of out_proj.
- **Growth:** fit r_t ≈ r_T (t/T)^{γ_h} over the trace, where T is the current position. γ_h is the growth exponent.
- **KV head (K or V).** The stored error ΔK and ΔV is fixed once written. Then r_t = ‖W_{o,h}(Σ_i â_{ti} v̂_i − Σ_i a_{ti} v_i)‖², with a the attention weights and hats marking quantized values. γ comes from the same fit.
- **Price:** P = (1/ΔB) Σ_{t=T}^{T_end} r_T (t/T)^{γ}, where ΔB is the bytes freed and T_end is the planned text length.

Both head kinds come out in one unit: projected output-error energy over the rest of the text, per byte freed. Lower the head with the lowest P next.

**Why KL or a gradient ranks differently.** A replayed KL window or a gradient only sees error up to now, r_T. It never sees γ.
- **Example 1:** a slow-decay head with weak erasing (g ≈ 1, small β) and a head with strong delta-rule erasing can have the same KL today. Under repeated rounding the first head's error grows while the second's stays bounded, so P lowers the second first.
- **Example 2:** a V head whose error does not compound (γ ≤ 0) and a state head with the same current KL. P lowers the V head first.
- **Write rules:** round-to-nearest can freeze small updates, so its error grows while its short-window KL looks low. That fits the rule KL scored at .38 that lost 7 points.

**3. Nearest published work**

- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2611.38968). It splits bits between KV and state by measured nats, at layer level. It has no per-head price, no horizon term and no ordering as the text grows.
- It also reports that layer sensitivity does not follow the decay half-life. That is why P measures γ under the actual code rather than reading it off g.
- [ReplaySSM](https://arxiv.org/abs/2610.13778) relates error to decay in its analysis but measures the size of the error with KL.

I only opened the abstract pages; the full PDFs were not readable.

**4. Cheapest test that kills it, and what it could gain**

All three checks run on saved files, if the traces from step 443 and the per-head KL prices are saved:
- **(a) Write rules:** compute P for the nine rules. If the rule KL scored at .38 is not in P's worst three, the score is dead.
- **(b) Head order:** if P correlates with the KL price at ≥ .97 across the 768 state heads, it gives the same order and is capped near +0.75. Dead.
- **(c) Static sets:** if P orders the eight 192-head sets below KL's .905, it is dead.

**Possible gain.** On head order alone I do not expect more than 3 points; the +0.75 [0.12, 1.50] ceiling suggests as much. The route above 3 points is pricing bits and write rule together at equal bytes. KL's one known misorder costs 7 points at 8K .50, so a price that avoids it could recover up to 7 points wherever KL would have picked that rule. How often KL picks it, and whether the gain also clears 1.9 counter lines, is not measured. Test (a) is what decides it.

Sources:
- [When Dynamic Scaling Fails (NeurIPS 2026)](https://neurips.cc/virtual/2026/173810)
- [When Dynamic Scaling Fails (arXiv PDF)](https://arxiv.org/pdf/2610.15139)
- [LeapQuant](https://arxiv.org/pdf/2609.38166)
- [Quantizing Recurrent Language Models Is Easier Than You Think](https://arxiv.org/pdf/2611.01864)
- [Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/abs/2611.38968)
- [ReplaySSM](https://arxiv.org/abs/2610.13778)
