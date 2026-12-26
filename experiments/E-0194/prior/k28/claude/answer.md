```
VERDICT: GO
The open question is whether pricing the signed cross-write term changes the head widths and KV lowering times that the diagonal GGA cost picks at a fixed byte cap. Nobody has measured this, so the size is unknown and that is the first measurement. The only size reported is how far the diagonal cost is off: readout error ran 0.17–2.4× the independent-noise value, with lag-one correlations up to 0.23 (2609.30950 §2, §6).

Closest works
- Low-Bit GDN GGA+PW, arxiv.org/html/2610.39931 (2026-10). §4.2.2 Eq. 8: C^GGA_{u,b} = (1/2N_u) Σ_t ‖G^wb_{u,t} ⊙ ΔS^(b)_{u,t}‖_F², described as "diagonal sensitivity weighting" of "single-perturbation quantization residuals". §4.2.3: "solved by global dynamic programming". App. B.5 leaves full-attention KV out of the budget. Shares the adjoint unit, per-head widths and the exact solver. Differs in pricing: it adds per-write squares, with no cross-write terms and no KV.
- Quantizing Recurrent LMs Is Easier…, arxiv.org/html/2611.01864 (2026-11). §4.3 Prop. 3: "rounding errors from different steps can reinforce one another under RTN… Under SR, these interactions vanish in expectation". Fig. 3d shows the cross term is mostly positive under RTN. It shows the effect exists, but its allocation is "rank heads… by their average decay" (§4.2), with no budget optimizer.
- Low-Bit Recurrent States, arxiv.org/html/2609.30950 (2026-09). Prop. 1 assumes noise "uncorrelated across rows and write-backs… Cross terms vanish". §6 says correlated rounding needs "further study". Its allocation is water-filling and covers state only.
- STEPQuant, arxiv.org/html/2609.38169 (2026-09). Its lifetime-weighted cost is retention-only. It notes cross-row terms (not cross-time) of at most 3.1% (§4.1). App. B/C did not fit in the fetched text, so I did not see them.
- Joint KV+State Quantization, arxiv.org/html/2611.38968 (2026-11). §4.5 picks (b_kv, b_s) by grid search, uniform within each memory. §4.2: KV errors are "committed once" and never lowered.
Outside the field: CLADO (arXiv 2307.05657, seen only in a listing) runs an integer quadratic program with cross-layer terms for weights. That is the same idea across space rather than time.

Need: a serving engine has to split one byte cap between state and KV (2611.38968 abstract). Today people use GGA+PW (69.83 vs STEP+PW 63.67, Table 1), uniform splits, or heuristic KV demotion (PM-KVQ, Geodesia-KV).

Comparators a plan must beat at matched packed peak:
1. GGA+PW with the diagonal cost.
2. The same widths with stochastic rounding, which removes the cross term in expectation (2611.01864).
3. Error feedback, at 4-bit KV with 6-bit state (2611.38968).
If 2 or 3 closes the gap, the cross-term pricing buys nothing.

Not opened: the GGA text past 100k characters, the PDF bodies (binary), CLADO and PM-KVQ full text. RDKV was read only from its abstract page.
```
- 2610.39931 GGA+PW: part. Same unit and solver; differs at the pricing step (diagonal, no KV).
- 2611.01864: part. Has the cross-term observation; no allocator.
- 2609.30950: part. Assumes no cross terms; flags them as open.
- 2609.38169 STEPQuant: part. Retention-only cost; cross-row, not cross-time.
- 2611.38968 joint KV/state: part. Shares the joint cap; uniform widths, grid search, no lowering.
- 2610.15139 (and NeurIPS 173810 twin): different. Scale feedback; per-layer only.
- 2610.15709 BDR+LRB: different. Fixes lost updates in the codec; no allocation.
- 2611.35589 Fisher knapsack: different. Weights only; block-diagonal cost.
- 2609.24298 KV-COBRA: different. Exact DP over KV only; diagonal surrogate.
- 2505.18610 PM-KVQ (both entries): part. Progressive KV lowering; heuristic timing; no state.
- 2608.23599 Geodesia-KV: part. One-way page demotion priced by attention mass.
- 2605.08317 RDKV (web only): different. One-shot per-token KV allocation after prefill.
- 2603.08727 ARKV / 2611.29497 Gossamer: different. Heuristic KV action utilities.
- 2611.12127 and 2612.29580: different. 16-bit RTN bias; SR or fp32 heads as the fix.
- 2610.16020: different. Compensation of weight error.

Sources: [2610.39931](https://arxiv.org/html/2610.39931), [2611.01864](https://arxiv.org/html/2611.01864), [2609.30950](https://arxiv.org/html/2609.30950), [2609.38169](https://arxiv.org/html/2609.38169), [2611.38968](https://arxiv.org/html/2611.38968), [2605.08317](https://arxiv.org/abs/2605.08317), [CLADO 2307.05657](https://arxiv.org/abs/2307.05657v1)
