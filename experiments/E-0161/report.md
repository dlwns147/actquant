# E-0161: first operation where the packed decode step and the scored step differ

status: p1 done (no commit). Details and every number: `results/probes/p1.md`.

## p1

- **Heads.** About 51 fast-decay 2-bit heads hold 99.07 % of the 10.2 M resync mismatches in G7, DB7 and a (47 in b, d); per-head counts are equal in every plan, so the total does not move between plans. Mean ln decay of these heads −6.3 to −0.6 per step, against −0.054 median for clean heads. The five drifting heads have 0. The b / d outliers (5/21, 3/13, 2/20, 23/12) are the same kind of head, given 3 to 6 bit.
- **First divergence.** The pre-encode tile. Same logical state and queue (0 queue bytes unequal); worst head DB7 6/30: packed tile equals float64 (≤ 3.7e-23), scored tile carries 3e-8 to 1.2e-7 noise (about 1 ulp of the logical state), so factors (packed on the fp16 floor) and 54–57 % of codes differ. Same tile through either codec: 0 unequal. State ≤ 1.2e-7, o 0 unequal. Same on b 5/21 (6-bit, 89–97 % codes) and on tie-class heads (tile differs at 70 % of entries, codes 0).
- **Cause class.** Arithmetic order: the scored path keeps O + queue summed in fp32 and recovers the tile by cancellation; where the true tile is below ulp(S) it is noise. Ruled out: stale or misaddressed state, codec, fp16 overflow, harness.
- **Change tested once.** `so=1` (packed kernel in the scored order): worst head codes unequal 8.8–9.4 k → 0 / 42 / 68 / 909 at 2 warps; not bit-equal; 6-bit b 5/21 stays 0.6–13 k. Reduction layout differs from the scored kernel; no one-line replacement.
- **How much.** One-step relative state difference packed vs scored: 8e-8 (worst head), 0 (tie head), max 1e-4 (DB7 L6) and 9e-3 (b L5, two heads with fp8 queue byte flips) against 5e-3 median / 3e-2 max for the scored path with q, k, v moved by one bf16 rounding step (proxy, not a batch run). o: 0 of 8,704 two-bit values unequal. Scored batch of 4 vs single: bit-identical.
- GPU time 0.42 GPU-h. Plan consequence (fixed by the plan): equality unresolved → the published comparison is qualified instead.
