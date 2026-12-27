```
VERDICT: GO. No paper I could open chooses per-head state widths with a score that covers coherent (same-sign) error build-up across writes, or with per-head write constants that equalise forgetting. Every opened score either sums squared errors (GGA Eq. 8, Gramian Eq. 3, STEP L_u) or uses decay alone (2611.01864 §4.2). Evidence that this omission matters exists, but nobody has measured its cost to allocation: 2609.30950 §2 finds lag-one error correlations up to 0.23 and readout error 0.17–2.4× the independent-noise value. Size unknown; the first measurement is the new score vs GGA+PW at equal packed bytes on Qwen3.5-4B.

Closest works (full HTML opened unless marked):
- 2610.39931 GGA+PW (2026-10), §4.2.2: Eq. 8 is "an average of squared-norm terms" (gradient-weighted residual) solved by exact DP over {2,4,6,8}. It has no explicit per-head decay normalisation and "does not multiply by the STEP lifetime weight". It shares the budget, the head unit and the DP. It differs in the score step (no coherent term) and the write-constant step (none). Result: 4B 69.83 vs STEP+PW 63.67, which shows the score choice is worth about 6 points.
- 2609.30950 Low-Bit Recurrent States (2026-09), Prop. 1: assumes noise "uncorrelated across rows and write-backs". Its heuristic "overestimates the gain over uniform four-bit by 1.7–2.6×". It shares the decay-weighted score and log2 water-filling. It differs in the score step, and it has no equaliser.
- 2611.01864 (2026-11), §4.3 Prop. 3: "rounding errors from different steps can reinforce one another under RTN". This is the coherent term itself, but it is not used for allocation: §4.2 ranks heads "by their average decay".
- 2609.38169 STEPQuant (2026-09), Eq. 7: L_u = Σ exp(2jℓ_u), gate decay only, with FP16 pivots. It differs at the same steps as GGA.
- 2608.27513 DAMP: abstract only. It is decay-aware, FP16/INT8, at 9.9 bits.

Ids from the files:
2610.39931 part (score); 2609.30950 part (score, independence); 2611.01864 part (coherence shown, not allocated); 2609.38169 part (score); 2608.27513 part (decay-only selection, abstract only); 2610.29545 PACE part (8/4 by retention, listing only); 2610.15709 BDR different (rounding, not widths); 2609.39185 LDD different (dither); 2610.15139 / NeurIPS-173810 different (scale feedback, per layer); 2611.38968 different (uniform widths + error feedback); 2609.04490 different (feedback, GRU); 1901.06588 part (swamping theory, no allocation); 2612.29580 part (slow heads in FP32, bf16 only); 2612.07603 different; KV allocators (EvolKV, MOSAIC, KV-COBRA, RDKV, 2611.35589) different (no recurrence).

Need: real. Teams serving GDN hybrids under a state byte cap use GGA/STEP-style DP plus pivots (2610.39931), or DAMP/PACE 8-vs-4 decay splits in SGLang. Nobody calibrates write constants to equalise forgetting; FastRebase and SPARE use rank, not width.

Baseline a plan must beat: GGA@44 + PW-S8 (4B 69.83, 9B 78.63 seven-task macro), same pivots, same DP, same bytes. Second check: STEP+PW.

Seen only in a listing: QBitDelta (Research Square rs-12098009; its retention-and-query-aware per-head score is the most likely prior and must be read before committing); 2612.02307; DAMP full text. Would not open: QBitDelta page (title only).
```

Sources:
- [GGA+PW, arXiv 2610.39931](https://arxiv.org/html/2610.39931)
- [Low-Bit Recurrent States, arXiv 2609.30950](https://arxiv.org/html/2609.30950)
- [Quantizing Recurrent LMs, arXiv 2611.01864](https://arxiv.org/html/2611.01864)
- [STEPQuant, arXiv 2609.38169](https://arxiv.org/html/2609.38169)
- [DAMP, arXiv 2608.27513](https://arxiv.org/abs/2608.27513)
- [QBitDelta, Research Square](https://www.researchsquare.com/article/rs-12098009/v1)
- [PACE, arXiv 2610.29545](https://arxiv.org/pdf/2610.29545)
- [Joint KV + state, arXiv 2611.38968](https://arxiv.org/pdf/2611.38968)
- [Shared value basis, arXiv 2612.02307](https://arxiv.org/pdf/2612.02307)
