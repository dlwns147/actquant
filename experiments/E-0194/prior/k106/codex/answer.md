```
VERDICT: GO — Whether excluding stalls below the instantaneous decay-dependent threshold improves correctly finished answers over rounding every stall stochastically at equal memory is unresolved. Size unknown. Measure that difference first.

The decision at each write
1. Compute the updated entry and its nearest stored code.
2. Check whether the code would remain unchanged despite a nonzero update.
3. For those entries, compare the lost fraction of a grid step with (1 − current head retention)/2.
4. Use stochastic rounding above that threshold and nearest rounding everywhere else.

Closest full texts

December 2026 — https://arxiv.org/html/2612.29580v1
Appendix E: “The first rounds every entry to nearest except stalled entries (nonzero updates that would round back to the stored value), which it rounds stochastically.”
This establishes steps 1, 2 and 4. It omits step 3. On Qwen3.5-9B, stalls-only rounding beat the complementary control by 42.1 percentage points in budget hits and matched FP32 at BF16.

September 2026 — https://arxiv.org/html/2609.39185v1
Appendix D: “assigned once from calibration decays”. The memory-gated nearest/Weyl rule beat the better pure rule in 0/15 comparisons. It uses static memory classes without testing individual lost updates. Lemma 2 establishes the noise trade-off under uniform fractions, without deriving the proposed cutoff.

October 2026 — https://arxiv.org/html/2610.15709v1
Equation 9: “we correct a reversal only when |d| > ε_B Δ_t.” A fixed magnitude guard of 0.25–0.30 selects deterministic directional corrections for reversals.

November 2026 — https://arxiv.org/html/2611.12127v1
Table 3: “bf16 SR on all heads, same storage as bf16 RTN.” Qwen3.5-9B accuracy rose from 70.8% to 87.6%. No selection.

October 2026 — https://arxiv.org/html/2610.39931v1
Appendix B: “PW-S8 denotes a window length of m=8.” GGA allocates precision and buffers writes. It leaves the proposed rounding decision open.

Need and comparison
The need is real. NVIDIA already uses FP16 stochastic state rounding in Nemotron 3 Ultra (June 2026, https://arxiv.org/html/2606.15007v1). Compare GGA+PW-S8 with nearest, full stochastic, stalls-only stochastic, Weyl and the proposed rule under identical measured bytes. Report the fraction of stalls excluded and correctly finished answers. The threshold itself allocates rounding interventions, not storage.

Settings
Weights — GGA uses BF16 rather than W4. Isolated effect unknown.
Items — GGA uses frozen benchmark lists. Selection effect unknown.
Sampling, inherited — GGA matches 1/.95/20. December’s study uses .6/.95/20. Isolated effect unknown.
Cap and metric — November Table 2 finds 108/150 BF16-only 32K caps finish at 128K.
PW — GGA@4+PW-S8 beats GGA@5 by 2.61/0.41 points on 4B/9B at similar storage.
Inherited clip .5 and lambda .05 — unverified, retired arms only.
Exact window, KV codec, forgetting and modified comparator implementations — no isolated effect established here.

IDs (* = project listing only)
2612.29580 | part | identical stall test and stochastic rescue, no second gate
2609.39185 | part | calibrated decay selects rounding rule
2610.15709 | part | fixed magnitude guard and deterministic reversal correction
2611.12127 | part | unconditional stochastic rounding
2611.01864* | part | stochastic rounding suppresses correlated errors
2608.27513 | part | decay determines offline precision allocation
2609.30950* | part | decay weights propagated error
2609.38169* | part | propagates write errors to future reads
2610.39931 | part | buffered writes and head allocation
2609.38166* | different | delays requantization
2610.29545* | different | periodic state encoding
2610.15139* | part | diagnoses coherent losses and scale feedback
NeurIPS2026-LCFM-173810* | part | same scale-feedback diagnosis
NeurIPS2026:173810* | part | same scale-feedback diagnosis
2611.38968* | different | joint widths and error feedback
2611.40077* | different | changes retention itself
2610.16020* | different | compensates inherited error
2610.18139* | different | feedback coefficients shape quantization error
2609.04490* | part | repeated state write-back damage
2604.12374* | part | unconditional FP16 stochastic rounding
2606.15007 | part | deployed FP16 stochastic rounding
2603.06060* | part | random-bit precision in stochastic rounding
2608.15914* | part | nearest-rounding absorption
2605.07755* | part | recurrence error persistence
2609.26425* | different | query-weighted centroid selection
2610.39418* | different | recurrence transformations
2505.18610* | different | KV precision allocation only

All five closest full texts opened. No direct measurement of the proposed cutoff was found.
```