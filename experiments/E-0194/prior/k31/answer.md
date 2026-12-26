# Codex: GO
```text
VERDICT: GO — Whether allocating recurrent-state bits by the worst replayed confidence losses improves held-out generation over gradient-based allocation at equal bytes remains unmeasured. Size unknown.

The proposed sequence
1. Generate reference trajectories and identify confident full-precision predictions.
2. Screen candidate precision changes using first-order estimates.
3. Replay identical prefixes with actual candidate state quantization and measure one-sided probability losses.
4. Aggregate the largest losses across trajectories and allocate runtime memory accordingly.

Closest published work — full texts opened

Huang et al., October 2026
https://arxiv.org/pdf/2610.39931
GGA, Appendix B.3: “State residuals and writeback adjoints are paired at the same sequence and token positions, and Eq. (8) is averaged over these snapshots.”
Already solves global recurrent-state allocation. Squared-gradient-weighted residuals determine the final allocation through dynamic programming. No candidate replay objective or trajectory tail.

Qin & Shao, December 2026
https://arxiv.org/pdf/2612.29580
Appendix D, Table 11: “Change in log p(</think>) at the fp32 stop (nats)”
The bf16 row reports −1.59 and −1.87 nats on Qwen3.5-4B and 9B. This is strikingly close to step 3. They diagnose a particular stopping failure and promote heads by decay speed.

Zhang et al., August 2026
https://arxiv.org/pdf/2608.27513
DAMP, Appendix A.2: “The model generates 4,096 tokens with FP32 recurrent-state storage”
Shares self-generated calibration and candidate simulation. Equation 16 averages decay-weighted state errors.

Bao et al., September 2026
https://arxiv.org/pdf/2609.39801
RATIO, §3.2.1: “we aggregate its occurrence-level probability shifts across reasoning positions and compute the average shift separately for each quantized model”
Identical-prefix probability comparisons already exist. They identify amplified tokens for logit penalties.

Li et al., February 2025
https://arxiv.org/pdf/2502.04420
KVTuner, §5.2: “the final LLM inference accuracy is utilized to search the Pareto optimal layer-wise KV precision pairs”
Screening followed by direct evaluation already exists for KV allocation.

Need and decisive comparison

Hybrid-model serving genuinely needs this. Qin & Shao reduce excess budget hits from 21.4 to 2.6 percentage points by protecting the slowest tenth of heads. GGA+PW-S8 reaches 69.83% versus STEP+PW-S8’s 63.67% on 4B (Table 1).

Compare against GGA+PW-S8 with identical codec, actual storage and calibration compute. First measure whether tail-based replay beats both GGA and mean replay on unseen free-generation accuracy and budget exhaustion. Establish that the confidence-loss tail predicts those failures before claiming a theoretical advantage.

IDs — full text inspected
2610.39931 | part | gradient cost decides allocation
2612.29580 | part | stop-token replay, decay-based selection
2608.27513 | part | generated calibration, mean state distortion
2609.39801 | part | mean probability shifts, logit intervention
2502.04420 | part | pruned search, KV task accuracy
2609.30950 | part | Gramian allocation, held-out NLL
2609.38169 | part | lifetime-weighted state distortion
2611.38968 | part | uniform widths and feedback

IDs — local listings only
2611.07552 | part | heterogeneous recurrent ranks
2610.36617 | part | spectral rank allocation
2612.12939 | part | finite-window Fisher pruning
2608.30386 | part | decay-based checkpoint compression
2610.15139 | part | layerwise recurrent damage
NeurIPS2026-LCFM-173810 | part | scale-state feedback
2611.01864 | part | teacher-forced state loss
2610.15709 | different | update-preserving rounding
2609.38166 | different | buffered writes
2610.29545 | different | periodic encoding
2609.39185 | different | state dithering
2609.04490 | part | writeback damage measurement
2610.29378 | part | self-generated distillation
2609.26708 | part | student trajectory distillation
2607.28495 | part | fixed-prefix cache intervention
2607.11317 | part | rescored trajectory monitoring
2604.13440 | part | full-model KL sensitivity
2605.02404 | part | token-distribution agreement
2610.00694 | part | shared-prefix decision flips
2608.06564 | part | margin-based flip prediction
NeurIPS2026-156960 | part | first-order flip prediction
OpenReview:34VlQmtqkM | part | composable margin estimates
2608.21019 | part | uncertainty-preserving calibration
2405.00632 | part | confidence degradation
2024.findings-naacl.124 | part | confidence degradation
2609.24322 | part | decision-sensitive precision
2611.37751 | part | termination-sensitive expert allocation
2611.14418 | part | uncertainty-triggered precision
2611.28318 | part | equal-byte NLL search
2609.25916 | part | surrogate then end-to-end search
2608.30564 | part | local screening, global selection
2607.23047 | part | averaged sensitivity
2611.35589 | part | Fisher allocation
2611.07217 | part | gradient-guided tile selection
2605.18475 | part | reconstruction preferences
2609.33923 | part | random-probe sensitivity
2609.01587 | part | measured layer restoration
2609.34866 | part | proxy versus downstream loss
1811.08886 | part | hardware-constrained precision search
2509.12019 | part | automated weight-bit search
2610.25431 | part | cache allocation by task score
2509.08315 | part | evolutionary cache allocation
OpenReview:Ha1JYBbjAn | part | equal-cost teacher-forced KV loss
2610.18642 | part | gradient-weighted KV allocation
2506.08018 | part | gradient-based KV importance
2505.18610v2 | part | progressive KV allocation
2505.18610 | part | progressive KV allocation
2605.08317 | part | rate-distortion allocation
2605.06675 | part | rate-distortion allocation
2612.22714 | part | query-weighted distortion
2608.28911 | part | semantic quality cliff
2609.24298 | part | joint bit-rank allocation
2610.19605 | part | pair-norm sensitivity
2610.11245 | part | query-based precision
2608.04074 | part | query-based precision
2512.19206 | part | query-aware mixed precision
OpenReview:yjr2jX41qO | part | channel-level KV allocation
2612.21564 | part | cross-loop residual allocation
2609.23125 | part | aggregate loss understates damage
byteshape-2026-07 | part | fidelity-ranking limitations

No selected full text failed to open.
```

# Claude: GO
```
VERDICT: GO
Still open: would allocating per-head GDN state widths by losses measured on the model's own replayed generations, scored on confident full-precision tokens and taking the worst case across texts, beat the strongest current practice (GGA: gradient cost on WikiText, averaged over snapshots) at equal bytes? Size unknown. Nobody has measured it, so the first measurement is GGA vs replay-max at @44/@66 on GGA's seven-task macro-average.

Closest works
- arXiv:2610.39931 GGA (2026-10; full HTML opened). §4.2.2: Eq. 8 "uses diagonal sensitivity weighting on the reference trajectory…" and "averages over the calibration snapshots". §5.1: "offline calibration on 32 segments from the WikiText-2 training set". The measured KL I_u in §3.1/App. C.2 is only a diagnostic, "a single intervention on each head". No predicted-vs-measured comparison is given. Shares: per-head state widths, global budget. Differs at every step: the cost is first-order, the texts are a corpus, the aggregate is a mean, all tokens count. Measured stakes: 4B @44 GGA 50.92 vs STEP 31.44, and 69.83 with PW.
- QBitDelta, Research Square rs-12098009 (seen only in a listing; the page had no body text). It scores candidate widths per GDN head by reconstruction error that survives to later calibration queries, plus the shift in head output. Reported KL vs uniform 4-bit: −66.5% on 0.8B. This is the nearest "measure at candidate widths" result. Its aggregate and texts are unknown, and it has no long-generation tail.
- arXiv:2609.30950 (2026-09; opened). An Eq. 4 high-rate rule uses decay only, with "no calibration data" and no KL measured at candidate widths.
- arXiv:2208.11580 OBC (on file). Measures the loss per layer at each candidate width, then runs a DP, but for weights, with additive mean losses.
- Self-calibration, NAACL 2025 (2410.17170; abstract only). Calibrating on the model's own generations is competitive with or better than real data, but this is for weights.

Ids from the files
2610.39931 part (step: cost/texts/aggregate) | 2609.38169 part (local metric) | 2609.30950 part (rule, no measurement) | 2608.27513 part (decay) | 2610.29545 part (ranks heads by retained error, mean) | 2611.38968 part (uniform widths) | 2612.29580 part (replay log-p drop of a confident token, bf16, no allocation) | NeurIPS2026:173810 / LCFM-173810 part (learned per-layer allocation collapses) | 2208.11580 part (weights) | 2611.35589 part (Fisher × measured error, weights) | 2609.25916 part (end-to-end search, weights) | NeurIPS2026-156960 part (first-order under-predicts flips; FP margin predicts) | 2608.06564 part (margin model) | 2609.24322 part (top-gap allocation, retrieval) | 2605.02404 part (EAR metric) | 2405.00632 part (confidence drop) | 2612.21564 part (measured KL choice, KV; accuracy did not follow) | 34VlQmtqkM part (margin composition) | 2611.37751 part (Fisher knapsack, MoE) | 2610.38095 part (AutoQuantize, weights) | 2505.18610 different (KV) | 2611.12127 / 2612.07603 / 2610.15709 / Q-Mamba / Quamba2 different (codec, not allocation) | 2611.28318 / 2610.25431 / 2509.08315 / 2605.18475 / 2607.23047 different (search over weights/KV)

Need: real. Anyone serving Qwen3.5 with low-bit GDN state today would use GGA (or PACE/DAMP heuristics), calibrated on corpus text and averaged. The tail is unmeasured. Two warnings: LoopDelta's KL-optimal choices did not improve accuracy, and 173810 found allocation worth little at 32K. A plan must show accuracy, not only KL. Note too the bf16 replay noise of about 0.5 nat per 512 tokens: a max taken over texts must clear it.

Strongest comparator: GGA (+PW) at equal packed bytes, with the measured I_u single-head KL as a second baseline.
Did not open: QBitDelta body, the KL Lens full text (2604.13440), the PACE full text (abstract only).
```

Sources:
- [GGA 2610.39931](https://arxiv.org/html/2610.39931)
- [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1)
- [Low-Bit Recurrent States 2609.30950](https://arxiv.org/html/2609.30950)
- [PACE 2610.29545](https://arxiv.org/abs/2610.29545)
- [KL Lens 2604.13440](https://arxiv.org/abs/2604.13440)
- [Self-calibration 2410.17170](https://arxiv.org/abs/2410.17170?context=cs)
- [STEPQuant](https://arxiv.org/pdf/2609.38169)
- [Joint KV/state 2611.38968](https://arxiv.org/pdf/2611.38968)

