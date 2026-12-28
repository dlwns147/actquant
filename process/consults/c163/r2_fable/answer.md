**1. The five**
- **A.** Strongest: the only online, per-text sign estimate, and its oracle test (state-first vs KV-first) is cheap. Kill: its signal is the end-token hazard, which sums to about .03 far from the end, and the hazard-gradient plan on file lost 17 points on maths.
- **B.** Strongest: its score is goal-derived (probability of the right answer if asked now), which is the term the user allows. Kill: it picks d from the prompt, where facts say no pre-generation estimator is known, and cutting with memory free reads as added forgetting. [Lotfi et al.](https://arxiv.org/abs/2606.00206) also report models finding the answer and then abandoning it, so knowing it earlier need not mean ending earlier.
- **C.** Strongest: the right decomposition, bytes freed minus bytes of the tokens a cut causes, measured by paired continuations rather than gradients. Kill: the per-text sign signal is left open, so it is not yet a method.
- **D.** Strongest: the only one that moves the wall, and it needs no sign. Kill: its error model is symmetric noise, which facts contradict (error acts as a span shift), pricing build-up gained only .2–1.2 %, and its ceiling is V's 384 tokens; 65 % is overclaimed.
- **E.** Strongest: cleanest units (tokens of reach) and the best three-way "why only jointly" argument. Kill: a remaining-length probe is a "does not end" score, and a one-token derivative of it is A's failed gradient in another form.

**2. Root cause**
X prices error as harm, but a text is lost only if its right answer arrives after the wall, and a state cut moves that time with a sign that grows with time held.

ΔP(right) ≈ f_T(L\*) · [ΔB_u/ρ₂ − ΔT_u], with ΔT_u signed, against X's ½(g·e)², which is even in e.

I cannot tell which proposal was mine, so the change is relative to the A/C/E family: T is now "first token at which the right answer is available", and ΔT is measured by forks, not gradients. The reason is the −17 points and the .03 hazard on file.

**3. Solution: C's price, B's probe, E's units**
- **Computed:** ΔT per action (state-to-next-width vs KV) by paired cut/no-cut continuations on calibration problems with known answers, with B's forced-answer probe defining T.
- **Per-text sign:** one linear readout of the hidden state at the memory-full event, fitted on those forks; this is the unproven part.
- **Acts:** only when memory is full, lowering the unit with the largest ΔB/ρ₂ − ΔT; X's price orders units within an action.
- **Cost:** about 20 KB and one projection per event.
- **If NOT SIGNED:** D reduced to its wall part, cutting the queue only on heads already at 2 bit and trimming non-code bytes. That is engineering, not a method contribution.

**4. Tests (4 GPU-h)**
1. **No GPU:** on filed .50/.60 runs, paired length of items ending in both, by task. Kill: maths difference below +150 tokens or interval includes 0. Prediction: maths +400, puzzles −200.
2. **Fork (free):** frozen rule. I give SIGNED about 45 %.
3. **0.5 h:** forced-answer probe at +1,024 and +2,048 tokens on the fork arms. Kill: maths-minus-puzzles change in p(correct) ≤ 0, or probe-right predicts ending within 2K with AUC below .65. Prediction: +5 points.
4. **1.5 h:** A's oracle, 100 items at 4K .50. Kill: oracle − X below 3, or the readout captures under half of it on held-out items. Prediction: +5 and +2.5.
5. **2 h:** full method vs X, 200 items. Kill: below +2. Prediction: +3.

**5. Reviewer**
Not yet. "Quantization changes reasoning length" is a NeurIPS 2026 oral (Lotfi et al.), and length prediction for KV sizing is published ([Fuel Gauge](https://arxiv.org/abs/2603.10335)). What is new is the opposite, task-dependent sign from a recurrent state and its conversion to bytes. Missing:
- controlled causal evidence, since everything so far is post hoc;
- a mechanism for the sign;
- Lotfi's logit penalty applied to X as a baseline, which may give the same shortening with no pricing;
- a second model;
- gains larger than the ±6 intervals.

**6. Confidence:** 25 % that the merged method beats X by at least 2 points at .50.

Sources: [2606.00206](https://arxiv.org/abs/2606.00206), [2603.10335](https://arxiv.org/abs/2603.10335), [2506.02536](https://arxiv.org/html/2506.02536v2)
