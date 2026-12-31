# Codex: GO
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

# Claude: GO
```
VERDICT: GO — the core rule (round to nearest, and round stochastically only the entries where nearest would leave the stored code unchanged) is published, but only for a bf16 state. Nobody has measured whether it, or your added retention threshold, beats nearest rounding + PW or full stochastic rounding at 2–8 bit with equal bytes. Size unknown, so that is the first measurement.

Closest works
- arXiv 2612.29580 (Dec 2026), App. E, read in full. Its stalls-only arm rounds "every entry to nearest except stalled entries (nonzero updates that would round back to the stored value), which it rounds stochastically". It "matches fp32 on both models" (Qwen3.5-9B: budget hits −2.4 pts, accuracy +2.4). Shared: your steps 1 and 3. Differs: bf16 only, and there is no (1−a)/2 threshold. A decay-relative condition appears only in its unrounded skip arm, (1−a)·m < 2^−p (App. A).
- arXiv 2609.39185 (Sep 2026), App. D, "memory-gated rule". It uses nearest rounding where τ < τ* and Weyl dither elsewhere, set once from calibration decays. "Both pre-specified tests failed": within 5% in 10/15 cells, better in 0/15. At INT8, nearest beats SR outright on Granite (KL 7.98 vs 24.7 ×10⁻³, Table 4). Shared: a retention gate on the rounding choice. Differs: static per entry, not per write, and no stall test.
- arXiv 2610.15709 (Oct 2026), §3.2 Eq. 9. It moves an entry one step toward the write only "if d̃d<0 and |d|>ε_B Δ_t". It is deterministic, has no α term, and was tested at INT4 only. Shared: per-write rescue of lost updates. Differs: deterministic, guard set by magnitude.
- arXiv 2603.16731 (Mar 2026, found on the web, not on file), §3.1 and §5.1. It states the stall condition |Δ| < u/2 for decayed EMA states. On stochastic rounding: "SR is only a partial fix". It never gates SR per entry. This is optimizer state, not an LLM cache.

Ids from the files
2612.29580 same (step 1–3 core) | 2609.39185 part (retention gate) | 2610.15709 part (trigger) | 2611.01864 part (SR removes RTN error correlation) | 2611.12127 part (same-width SR restores) | 2609.04490 part (deadband; feedback, GRU) | 2606.15007 part (FP16 SR on the whole state) | 2608.15914 part (nearest-rounding absorption) | StateQuant repo part (nearest, stochastic and directional modes; listing only) | 2610.39931, 2610.29545, 2609.38166 different (codec and buffering, no gated rounding) | 2609.30950, 2611.38968, 2608.27513, 2610.15139, 2603.06060 different (allocation, theory or scale).

Is the need real: yes. Anyone serving a GDN hybrid with a low-bit state loses updates in slow heads. Today they keep fp32 or bf16 for slow heads, use full SR (Nemotron 3), or use GGA+PW with nearest rounding.

What a plan must compare with: GGA+PW with nearest rounding, full SR, and the ungated stall-SR rule of 2612.29580, all at the same width and bytes. Your (1−a)/2 gate only counts if it beats the ungated rule.

Settings
- State width (8 to 2 bit): published work sets it otherwise. 2612.29580 tested bf16 only. 2609.39185 shows that the winning rounding rule flips with model and format at INT8 (nearest rounding 3–5× lower KL on Granite).
- FP8 write queue of 8 (PW), inherited: stalls are then judged once per flush, not once per token. PACE (2610.29545, Fig. 4, dP 1/8/32) shows the buffer period changes the rounding error.
- Sampling at temperature 1, inherited: published work does not set it otherwise. 2612.29580 also samples.
- Others (items, cap, exact window, KV code, metric): no published work sets them otherwise for this question.

Not opened: StateQuant repo (listing only). The last parts of 2612.29580 and 2609.39185 HTML were read only through offset fetches. The 2610.15709 PDF was not opened; its HTML was.
```

Sources:
- [arXiv 2612.29580](https://arxiv.org/html/2612.29580)
- [arXiv 2609.39185](https://arxiv.org/html/2609.39185)
- [arXiv 2610.15709](https://arxiv.org/html/2610.15709)
- [arXiv 2603.16731](https://arxiv.org/html/2603.16731)
- [arXiv 2505.00347](https://arxiv.org/html/2505.00347v2)
- [BReD 2611.33951](https://arxiv.org/pdf/2611.33951)

