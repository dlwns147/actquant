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
