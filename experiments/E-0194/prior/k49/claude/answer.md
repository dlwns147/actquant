```
VERDICT: GO
Nobody has published a check of whether a "coherent" (signed-sum) term in per-head state damage, or one per-byte ranking shared by state heads and KV units, beats the best current recipe at a fixed memory cap. The recipe is GGA state allocation plus uniform KV4, where 4-bit KV costs ≤0.03 nats (2611.38968 §6.1). Size unknown, so the first measurement is how much the head ranking changes versus GGA, then accuracy at a matched packed peak.

Closest works:
- GGA (arxiv.org/abs/2610.39931, 2026-10), Eq. 8: C = (1/2N) Σ_t ‖G ⊙ ΔS‖²_F. A sum of squared, gradient-weighted single-perturbation residuals: the "independent" half of the proposal. Solved by global DP (dynamic programming) over a bit sum, not greedy. App. B.5 leaves full-attention KV out of the budget. Differs at: no signed-sum term, no KV.
- Joint KV/state quantization (arxiv.org/abs/2611.38968, 2026-11). §4.5 Eq. 14 states the shared-budget problem, but it is answered "by measuring ℒ on a grid… rather than by solving (14)". Widths are uniform; "We leave a mixed-precision scheme to future work" (§7.2). An additivity index says the two memories "can be allocated almost independently". Differs at: per-unit allocation.
- Quantizing recurrent LMs (arxiv.org/abs/2611.01864, 2026-11), §4.3 Prop. 3: "rounding errors from different steps can reinforce one another under RTN". Fig. 3d cross terms are "predominantly positive". Not used for allocation, which ranks heads by decay; no gradient; no sizes given. Differs at: the decision step.
- Low-bit recurrent states (arxiv.org/abs/2609.30950, 2026-09), §2: assumes noise "uncorrelated across rows and write-backs". In simulation it "overestimates the gain over uniform four-bit allocation by 1.7–2.6 times". This is the only measured cost of ignoring correlation, and it is synthetic. Differs at: Gramian MSE, not log-probability.
- STEPQuant (2609.38169) and DAMP (2608.27513, Eq. 15): decay-weighted sums of squared errors, state only. STEPQuant App. A.2: cross-row terms are ≤3.1% at H=1024 (cross-row, not cross-time).

Ids from the files:
2611.01864 part (shows the coherence, does not allocate)
2611.38968 part (shared budget posed, not solved per unit)
2610.15139 part (says coherent accumulation, per layer, not separated)
2612.29580 part (slow heads to fp32, no score)
2610.15709 different (fixes the rounding rule, not the allocation)
2611.35589 part (Fisher knapsack, weights only)
2609.25916 part (cross terms in the Hessian, weights only)
OpenReview:Ha1JYBbjAn part (per-head K/V only)
2603.08727 part (cap-triggered demotion, token level, KV only)
2611.29497 part (utility comparison under a cap, KV only)
2608.23599 part (one-way page demotion, KV only)
2612.18060 different (systems reclaim)
1901.06588 different (accumulator swamping)
2612.28739 / 2611.07552 different (rank, not precision)
NeurIPS2026:173810 part (learned per-layer allocation ≈ discarding the state)

Is the need real? Yes. GGA, STEPQuant and DAMP all allocate state bits on hybrid reasoning models (Qwen3.5/3.6, Kimi). Today people allocate the state alone at a fixed bits-per-element, and keep KV uniform or allocate it separately (RateQuant, 2605.06675: per-head gradient weights, seen only in search snippets). Risk: 2611.38968's near-additivity and cheap KV4 suggest the joint part may rarely move bytes. The coherent term is the more likely source of any gain.

Baseline a plan must beat: GGA (+PW) state allocation via DP, plus uniform KV4 (or RateQuant per-head KV), at an equal measured packed peak.

PDFs would not open as text; read via HTML instead. GGA's last ~21K chars and 2611.01864's appendix were not read. RateQuant and the KVmix/Argus/Elastic Precision results were seen only in search listings.
```
