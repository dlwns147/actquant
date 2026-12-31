```
VERDICT: GO
What remains open: nobody has picked the state's rounding rule (nearest, stochastic, read-shaped) per head or width from a predicted read error, and nobody has measured what one fixed rule costs under GGA+PW. Size unknown, so the first measurement is this: the predicted choice vs RTN-only GGA+PW vs the best rule found by measuring all three per width, at equal packed bytes.

Closest works (all full text, HTML):
- Low-Discrepancy Dither, arxiv.org/html/2609.39185 (2026-09). App. D gates the rule by decay alone: "rtn for entries with time constant below τ* and the Weyl dither otherwise". That rule failed its pre-set tests: it was "better in 0 of 15" cells and within 5% of the best pure rule in only 10 of 15. Shares: choosing a rule per entry. Differs: no read weight, no measured error correlation; App. A has only an uncorrelated-noise variance, σ²/(1−a²).
- LoReS, arxiv.org/html/2611.01864 (2026-11). §4.3 Prop. 3: under RTN, errors from different steps "can reinforce one another"; "Under SR, these interactions vanish in expectation". Table 6: the winner flips by mixer and width (Mamba-2 SR wins at INT8, loses at INT6; GDN favours RTN). Differs: one fixed rule (SR) for everything, no selector.
- Low-Bit Recurrent States, arxiv.org/html/2609.30950v1 (2026-09). §2 finds "lag-one error correlations up to 0.23" and readout error "0.17–2.4 times that of independent noise". Its Eq. 3 Gramian assumes uncorrelated errors and does not choose a rounding rule.
- Joint KV+State, arxiv.org/html/2611.38968 (2026-11). §7.3: "Stochastic rounding is the worst option of all, five times the deterministic cost" (4-bit: +5.248 vs +1.105 nats). It uses one rule for the whole state.

Ids from the files:
2609.39185 part (step 1, decay-only gate) | 2611.01864 part (theory, no selector) | 2609.30950 part (measures correlation, does not use it) | 2611.38968 part (global toggle only) | 2610.15709 part (sign-forced rule chosen from the write only, no read) | 2612.29580 part (per-head fp32/SR at 16 bit) | 2609.26425 QuantWM part (query-weighted choice of rounding level; summary only) | 2610.18139 part (error feedback for weights; snippet only) | 2611.12127 different (fixed SR) | 2604.12374, 2606.15007 different (fixed SR fp16) | 2603.06060 different (summation bounds) | 2610.39931, 2609.38169, 2608.27513, 2610.29545 different (widths, not the rule).

Is the need real: yes. Papers disagree on the sign: SR helps hybrids in 2611.01864, is 5x worse in 2611.38968, and Weyl dither beats SR in 15 of 15 cells in 2609.39185. Today practitioners fix one rule: Nemotron and LoReS use SR, GGA+PW and 2611.38968 use RTN.

Strongest comparator: GGA+PW with RTN, plus the cheap oracle, which is to measure all three rules per width on calibration texts and keep the best. If the predicted choice does not beat that oracle, the 1+2Σρ score adds nothing. The decay-only gate already failed against it (2609.39185 App. D).

Settings:
- State codec rounding: 2611.38968 shows that deterministic rounding with error feedback matters (×5). Error feedback is left out here, which may favour SR artificially. Inherited.
- Exact window: PM-KVQ also keeps the first token exact. Inherited.
- Sampling: OPEN, not read off the code.
- Others: no published work sets them otherwise.
Only in a listing: 2609.26425, 2610.18139. The PDFs of 2611.01864 and 2609.39185 would not open, so their HTML versions were used.
```

Sources: [2609.39185](https://arxiv.org/html/2609.39185), [2611.01864](https://arxiv.org/html/2611.01864), [2609.30950](https://arxiv.org/html/2609.30950v1), [2611.38968](https://arxiv.org/html/2611.38968), [2612.29580](https://arxiv.org/html/2612.29580v1), [2102.10732](https://arxiv.org/pdf/2102.10732), [2207.10321](https://arxiv.org/pdf/2207.10321)
