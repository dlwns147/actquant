# Codex: GO
```text
VERDICT: GO — Size unknown. Measure whether choosing rounding by predicted accumulated read error beats the best fixed rule and direct calibration search in correct, naturally completed answers at equal peak memory.

The proposed steps
1. Before deployment, measure each candidate rule’s single-write read error and successive-error correlation on calibration texts.
2. Multiply read-weighted error energy by one plus twice the decay-weighted correlation.
3. Choose the lowest score separately for each model and width.
4. Recode each head with that rule when its width falls.

Closest published work

Low-Discrepancy Dither, September 2026
https://arxiv.org/pdf/2609.39185
Appendix p.22, “A memory-gated rule”, already assigns nearest or Weyl rounding using calibration decay. Its test found “better in 0 of 15, criterion 8”. It chooses by memory duration alone. Section 6.1 finds Weyl reduces KL against stochastic rounding by 31% median.

Low-Bit Recurrent States, September 2026
https://arxiv.org/pdf/2609.30950
Section 2 reports “Readout error is 0.17–2.4 times that of independent noise” and lag-one correlations reaching 0.23 in simulations. Equation 3 allocates widths using independent-error theory. The observed discrepancy never enters rounding selection.

Quantizing Recurrent Language Models, November 2026
https://arxiv.org/pdf/2611.01864
Section 4.3 finds cross-step reinforcement “predominantly positive under RTN” and near zero under stochastic rounding. Tables 20 and 23 show Qwen INT8 AIME accuracy rising from 54.0% to 79.5%, budget hits falling from 792 to 275 of 1,920. They compare fixed rules.

Preserving Updates, October 2026
https://arxiv.org/pdf/2610.15709
Appendix A.5 says “BDR alone corrects the reversals after each step.” Table 7 shows GDN 8K perplexity falling from 79.76 to 63.15. The decision uses update direction.

GGA+PW, October 2026
https://arxiv.org/pdf/2610.39931
Section 5.1 uses “the frozen precision configuration at its corresponding nominal budget.” It selects head widths by loss sensitivity and buffers writes.

IDs reviewed (* means project listing only)
2611.01864 | part | derives cross-step reinforcement
2609.30950 | part | measures correlation and read distortion
2610.15709 | part | directional rounding
2609.39185 | part | calibration selects rounding by decay
2612.29580 | part | compares rounding and protects slow heads
2611.12127* | part | measures nearest-rounding generation effects
2609.38169 | part | propagated read sensitivity selects widths
2610.39931 | part | calibrated allocation and write queue
2611.38968 | part | grid selection and residual feedback
2612.12939* | different | calibration correction for pruning
2610.15139 | part | controls scale feedback
NeurIPS2026:173810* | part | same scale-feedback work
NeurIPS2026-LCFM-173810* | part | same scale-feedback work
2610.29545 | part | periodic rounding and head promotion
2608.27513 | part | decay selects precision
2604.12374* | part | fixed stochastic rounding
2606.15007* | part | fixed stochastic rounding
2609.38166 | part | delays rounding
2610.39418 | part | changes quantization coordinates
2609.04490 | part | compares write-back rounding interventions
2610.18139* | part | shapes errors through feedback
2603.06060* | different | random-bit precision bounds
2611.07552* | different | read-aware projection
2612.28739* | different | calibrated rank selection
2609.33051* | different | compresses reads
2609.26425* | part | query-weighted centroid selection
1807.08305* | part | task-weighted quantizer design
2505.18610 | part | progressive KV recoding
2612.18060* | part | runtime KV precision reduction
2605.06675* | part | distortion-based KV widths
2610.18642* | part | sensitivity-based KV allocation
2611.40077 | different | changes forgetting itself
github:HallerPatrick/StateQuant | part | implements separate rounding and allocation methods

Need and comparison

Hybrid-model inference engineers face real premature budget exhaustion. StateQuant already supplies GGA+PW, nearest, stochastic and directional rounding.
https://github.com/HallerPatrick/StateQuant/blob/main/docs/methods.md

Compare GGA+PW with identical width transitions under every fixed rule, Weyl, directional rounding, decay gating and direct calibration selection. Remove the correlation term separately. Measure whether lag one predicts accumulated error after recoding.

Settings
Weights — GGA §5.1 uses BF16, W4 interaction unknown.
Items — GGA samples seven benchmarks without completion filtering, selection effect unknown.
Sampling, inherited — GGA matches 1/20/.95, engine unverified.
Cap — GGA Appendix B charges 5.784 bits/value at 4B @4+PW, peak unknown.
Exact window — PM-KVQ §2 retains first token INT16, isolated effect unknown.
KV and PM-KVQ — 16→8→4→2 with sensitivity allocation. Table 4 equivalent versus direct shifting gains 26.25 points.
https://arxiv.org/pdf/2505.18610
State and GGA — 32 FP16 pivots, FP8 queue eight. Table 1 beats STEP+PW by 6.16 points. Inherited clip .5 and lambda .05 unverified.
Forgetting — κ=2 cuts MATH-500 thinking 11.7–18.6%.
https://arxiv.org/pdf/2611.40077
Joint grid — six-bit feedback adds 16 residual bits and 45.5 GSM8K points.
https://arxiv.org/pdf/2611.38968
Metric — GGA allows 100K tokens and stops repetition, isolated effect unknown.

All five closest PDFs opened.
```

# Claude: GO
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

