**1. Proposals**

- **A.** Strongest point: it names the term X discards, a first-order signed effect on when the text ends (T), set against a fixed wall (L*). Flaw: its signal is the gradient of the end-token hazard. That is the signal on file that ordered 49/63 pairs and still chose a plan that lost 17 points, and the hazard sums to about .03 thousands of tokens before the end, so the loadings a_{u,w} and the online estimate ẑ carry noise.
- **B.** Strongest point: it is the only proposal whose objective is derived from the goal (probability of a correct forced answer), not from the text not ending. Flaw: "cut the state before memory is full" with a budget offset d learned from the prompt is close to added forgetting. Forced-answer probing is published ([Dynasor/Certaindex 2412.20993](https://arxiv.org/html/2412.20993v2)).
- **C.** Strongest point: the decomposition dP = S·h·dL + S·Σdh/(1−h) is correct and shows where the sign enters. Flaw: it is not computable. It names the label-free signal as an open problem and has no method.
- **D.** Strongest point: the queue length q and the bit width b are coupled, so cutting q at 8 bit is mispriced. Flaw: it is contradicted by the facts. V bought exactly those 384 tokens and lost 5.0 and 8.2 points. It also still uses a squared price, which cannot see the task signs. 65 % confidence is too high.
- **E.** Strongest point: it prices value as net reach, ΔR = ΔB/k − ΔL, the clearest form of the goal. Flaw: ΔL comes from a one-token derivative of a length probe. That is the same kind of first-order hazard signal that already failed, and it is not validated in closed loop.

**2. Root cause**

A state cut moves the text's end time T with a sign that depends on the text, and the goal is a threshold on T, but X's price is even in the error:

  Right ≈ .97·P(T(π) ≤ L_wall(π)),  ∂Right/∂π ∝ −f_T(L_wall)·∂T/∂π (odd in e),  while X uses ½(g·e)² (even in e).

What I changed from round 1: I no longer think a per-head gradient can carry the sign, because the facts on file (the −17-point plan and hazard ≈ .03) kill it. The sign should be decided once per text, between two actions (state next or KV next). The signal should come from the goal (has the answer already formed?), not from the end hazard.

**3. Solution: answer-gated cut order**

- **What it computes:** once per text, at the first memory-full event, run a forced-answer probe (about 16 tokens on a scratch copy, nothing written back). Read a label-free answer-formed score: the probe's answer confidence and whether its answer agrees with the one before.
- **How it acts:** if the answer has formed, X's queue runs state-first. Forgetting old content then shortens verification, which matches the maths pattern. Otherwise it runs KV-first and holds the state, which matches the puzzle pattern.
- **Calibration:** one threshold, fitted on calibration texts with known answers against the measured fork outcomes. There are no hand values.
- **What stays the same:** the codec, widths and trigger are X's own, and no cut happens before memory is full.
- **Cost:** about 1 % of tokens, plus a temporary state buffer of one layer (about 0.6 MB).
- **If the fork says NOT SIGNED:** the sign story is dead and only the wall can move. Put forward D's sequencing, kept to the floor only: reclaim the queue (2,112 B a head, 1.62 MB in all) only after a head is at 2 bit and the wall binds, never at 8 bit. Kill it if 16K puzzle length rises by more than 100 tokens.

**4. Tests, cheapest first (about 3.5 GPU-h)**

0. **The running fork (no GPU).** Read the SIGNED / NOT SIGNED rule. From the same data, compute a per-text oracle: for each text, take whichever of state-lowered or KV-lowered ends earlier.
   - Kill: the oracle beats "always the state" by less than 3 points of texts ending by 8,192 tokens.
   - Prediction: +6.
1. **Probe validity (0.5 GPU-h).** Run the probe on the 200 fork prefixes at token 6,144, with nothing lowered.
   - Kill: AUC below .65 for "state-lowering ends this text earlier".
   - Prediction: .72.
2. **Policy against X (2 GPU-h).** 200 items × 1 seed, 4K at .50.
   - Kill: gain below +2 points, or ended texts less than 95 % right.
   - Prediction: +3.
3. **Generality (1 GPU-h).** 8K at .50, 100 items.
   - Kill: gain at or below 0.

**5. Reviewer view**

Possibly a contribution, if tests 0 to 2 pass. The finding is that recurrent-state error changes how long a model reasons, with a task-dependent sign, while KV error does not. Under one byte budget that turns precision choice into a stopping-time problem. The probe itself is borrowed (Dynasor, and [2606.00206](https://arxiv.org/abs/2606.00206) on quantized models thinking longer), so the novelty is the coupling. What is missing:
- a second hybrid model;
- a stated reason why forgetting shortens maths but lengthens puzzles;
- a response to "this is forgetting by choice";
- a theory for the gate. It is currently one threshold, which a reviewer may still call a heuristic.

**6. Confidence:** 25 %.

Sources: [Dynasor/Certaindex 2412.20993](https://arxiv.org/html/2412.20993v2), [Dynasor-CoT blog](https://hao-ai-lab.github.io/blogs/dynasor-cot), [2604.06787](https://arxiv.org/pdf/2604.06787.pdf), [CGR 2509.07820](https://arxiv.org/html/2509.07820v2), [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/116107)
