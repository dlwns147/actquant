```text
VERDICT: GO — Whether signed, age-specific answer utility improves natural-end accuracy over the best joint state/KV allocation at equal peak bytes remains unmeasured (size unknown).

THE DECISION
1. Pair calibration continuations and estimate correct-answer log-odds changes across retention times.
2. Price each precision reduction by lost historical content and added rounding noise.
3. Execute predicted improvements immediately.
4. When full, choose the least damaging remaining state or KV reduction per byte.

CLOSEST FULL TEXTS

Joint KV-State Quantization, Nov 2026
https://arxiv.org/pdf/2611.38968
§4, Eq.14: “measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier of memory against loss”. Joint objective already published. Uniform widths at fixed length leave steps 1–3 open.

Cannot Forget, Cannot Stop, Dec 2026
https://arxiv.org/pdf/2612.29580
Table 1: “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting slow heads removes 88% of excess budget hits. Table 11 measures identical-prefix stopping log-probability, −1.87 nats on 9B. Neither estimates correctness by content age.

Forget Faster, Think Shorter, Nov 2026
https://arxiv.org/pdf/2611.40077
Appendix F.4: “the mean age and the share of ages above any threshold do not increase with κ”. Establishes age reweighting and beneficial forgetting, using one global intervention.

GGA+PW, Oct 2026
https://arxiv.org/pdf/2610.39931
§4.2: “The sum of these head costs then forms the global allocation objective.” Squared gradient-weighted residuals cannot reward beneficial forgetting.

PM-KVQ, Jul 2026 revision
https://arxiv.org/pdf/2505.18610
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. Progressive KV allocation only.

ID SCREEN
F = full text examined, P = partial text examined, L = local listing only. No attempted PDF failed.

arXiv:2611.38968 | part | F joint fixed-width optimization
arXiv:2612.29580 | part | F slow-head protection and stopping replay
arXiv:2611.40077 | part | F global forgetting and age distribution
arXiv:2610.39931 | part | F unsigned per-head allocation
arXiv:2505.18610v2 | part | F pressure-triggered KV reductions
arXiv:2505.18610 | part | F same work
arXiv:2608.27513 | part | P decay-weighted channel precision
arXiv:2609.38169 | part | P lifetime-weighted state distortion
arXiv:2612.12939 | part | P memory-length correction for pruning
github:Jeevash23/inside-deltanet-hybrids | part | L imposed half-life versus language loss
arXiv:2609.30950 | part | L propagated readout error
arXiv:2611.12127 | part | L rounding changes reasoning length
arXiv:2611.01864 | part | L accumulated rounding errors
arXiv:2610.15709 | part | L preserve erased updates
arXiv:2610.15139 | part | L scale-state feedback
NeurIPS2026-LCFM-173810 | part | L same feedback mechanism
NeurIPS2026:173810 | part | L same feedback mechanism
arXiv:2609.39185 | part | L rounding-noise control
arXiv:2610.29545 | part | L periodic state rounding
arXiv:2608.30386 | part | L decay-based checkpoint compression
arXiv:2609.33477 | part | L discard distant prefix via replay
arXiv:2612.28739 | part | L head-specific rank allocation
arXiv:2611.07552 | part | L state projection and readout loss
arXiv:2610.36617 | part | L spectral rank allocation
arXiv:2612.02307 | different | L adaptive residual representation
arXiv:2611.14246 | different | L online rank maintenance
arXiv:2611.36893 | different | L checkpoint change coding
arXiv:2612.07603 | different | L compress resting states
arXiv:2612.04321 | part | L causal record deletion
arXiv:2609.33093 | part | L donor margins and retrieval distance
arXiv:2612.23920 | part | L state swaps and answer margins
arXiv:2609.32942 | part | L paired binding interventions
arXiv:2612.21548 | part | L paired recurrent answer transfer
arXiv:2611.01909 | part | L recurrent query transplantation
arXiv:2609.04434 | part | L separate memory ablations
2026.findings-emnlp.2061 | part | L same memory ablations
arXiv:2612.01267 | part | L state precision versus token agreement
arXiv:2612.20573 | different | L isolate recall pathways
OpenReview:b47jrUdTcU | part | L state signals and age quotas for KV
arXiv:2610.14754v2 | part | L recurrent signals rank KV
arXiv:2610.14754 | part | L same KV policy
arXiv:2609.27470 | part | L recurrent state guides video KV eviction
arXiv:2609.02029 | part | L hybrid per-head KV residency
arXiv:2612.17776 | part | L joint checkpoint/KV reuse scheduling
arXiv:2611.26153 | different | L migration scheduling
arXiv:2612.18060 | part | L dynamic KV precision reclamation
arXiv:2612.14202 | part | L mixed-precision KV execution
arXiv:2610.18642 | part | L budgeted gradient-weighted KV allocation
arXiv:2605.08317 | part | L joint KV eviction and quantization
arXiv:2605.06675 | part | L rate-distortion KV allocation
arXiv:2502.04420 | part | L layer sensitivity and mixed KV widths
arXiv:2506.08018 | part | L gradient-based KV widths
arXiv:2612.22714 | part | L calibrated KV distortion
arXiv:2611.29497 | part | L fixed-budget KV utility
arXiv:2610.07643 | part | L continuation-based KV valuation
arXiv:2610.03007 | part | L deletion cost during reasoning
arXiv:2606.03928 | part | L value-aware eviction
arXiv:2611.10096 | part | L coordinated KV precision
arXiv:2612.21564 | part | L calibrated residual bit allocation
OpenReview:Ha1JYBbjAn | part | L equal-cost KV precision interactions
arXiv:2607.16184 | part | L trade expert precision against KV
arXiv:2510.10964 | part | L memory-optimal reasoning frontier
OpenReview:b6qQmQ2F13 | part | L same frontier
arXiv:2612.11997 | different | L nontermination measurement
arXiv:2611.07946 | part | L task-specific rate-distortion objective

NEED AND COMPARATOR
Hybrid reasoning servers face a real allocation decision. Joint §6 reports 4B GSM8K accuracy .600 baseline, .595 KV4, .345 state8 and .030 KV2/state8. Compare against a recalibrated joint frontier combining GGA+PW, progressive KV and κ=2, including slow-head protection. Measure held-out paired accuracy at actual packed peak bytes.

SETTINGS
Weights — GGA §5 uses BF16. W4 interaction unknown.
Items — Joint §5 samples 200 GSM8K problems without completion filtering. 48.5% hit baseline cap.
Sampling (inherited) — GGA matches 1/.95/20. Forget Faster Appendix A adds presence penalty 1.5. Independent effect unknown.
Cap — Joint Eq.14 uses absolute cache bits. Ratio effect unknown.
Exact window — PM §2 preserves first token INT16 plus recent window. Effect unknown.
KV code — PM Table 4 equivalent versus direct shift gains 26.25 pp AIME pass@1.
State codec — GGA uses {2,4,6,8}, 32 FP16 pivots. Appendix B.5 charges PW8 1.03125 bits/value.
Clip and lambda (inherited) — no verified published equivalent.
Added forgetting — κ=2 saves 11.7–18.6% thinking on MATH-500 (Table 3).
PM-KVQ — 16→8→4→2. Learned K scaling unverified.
GGA — Table 7 beats STEP+PW by 6.16 pp on 4B.
S — Joint §6 feedback raises S6 .105→.560, costing 16 extra bits/value.
Metric — Forget Faster counts unfinished wrong. 2B gains 10 pp on MATH-500.
```