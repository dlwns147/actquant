```
VERDICT: GO
Remaining open point: nobody has measured how much of GGA+PW's loss comes from pricing heads with open-loop snapshot residuals instead of the deployed codec's own closed-loop error. The total gap at the 4-bit budget (@44) on Qwen3.5-4B is 4.4 pts (GGA@44+PW-S8 69.83 vs FP16-state 74.27 macro-avg, 7 tasks; 9B: 78.63 vs 79.58; arXiv:2610.39931 Table 1). How much of that gap is the residual source is unknown, so the first measurement is the closed-loop vs snapshot residual swap at fixed DP and budget.

Closest works (full text opened unless marked):
- arXiv:2610.39931 GGA+PW (2026-10). Shares the gradient price × candidate residual per head and a global budget solved by DP (§4.2.3: "Both stages are solved by global dynamic programming"). It differs at the error step. §4.2.2 defines ΔS = Q_b^STEP(S^FP) − S^FP; §4.2.1 takes gradients "On an unquantized calibration trajectory". App. A says "Finite-precision rounding, quantization feedback ... fall outside" its assumptions. It has no ablation of residual source or calibration set. Calibration is already general text (32×2048 WikiText-2, §5.1/App. B.3), not reasoning traces. Only the "recall names" part of the calibration change is new. Its evaluation has no retrieval task (AIME, HMMT, GPQA, HumanEval+, MATH500, IFBench, LCB).
- arXiv:2608.27513 DAMP (2026-08). Per-head top-16 channels by C_u = E[e(1+Σ Π a²)] (§5.1, Eq. 15). It uses no gradient, and its error is "simulate[d] INT8 quantization at the fitting anchors" of FP32 trajectories. Calibration is MATH/APPS/ARC generations (App. A.2). It differs at the price and the error step.
- arXiv:2611.38968 Joint KV/state (2026-11). Shares closed-loop error feedback in the write path. It does no per-head allocation: "uniform group quantization within each memory ... We leave a mixed-precision scheme to future work."
- arXiv:2609.38169 STEPQuant: abstract only ("allocates precision according to error magnitude and memory lifetime"). Full text not opened.
- arXiv:2612.12939 Corrected Fisher: abstract only. Window-length correction of Fisher for state pruning; trajectory type not stated.

Ids from files:
2610.39931 part (error step) | 2608.27513 part (price + error step) | 2609.38169 part (error step, abstract only) | 2611.38968 different (no per-head allocation) | 2612.12939 part (pruning, not codec error) | 2611.35589 part (Fisher×measured error knapsack, weights only) | 2208.11580 OBC part (measured losses + DP, no recurrence) | 2610.15139 / NeurIPS2026-173810 different (learned per-layer allocation) | 2610.29545 PACE different (codec, not allocation) | 2609.38166 LeapQuant different | 2610.15709 BDR+LRB different | github carrykernel different (error feedback, uniform) | 2611.01864 different | 2612.29580 different (fp32 head choice by speed, 16-bit) | 2611.07552 SPARE different (rank) | 2612.28739 FastRebase different (rank) | 2611.32969 different (recall capacity, no quantization)

Is the need real: yes. GGA authors and DAMP serve low-bit GDN state on Qwen3.5/Qwen3.6/Kimi-Linear. Today they price heads with residuals taken on FP trajectories (GGA, DAMP) or use uniform widths (Joint). Nobody prices the codec's actual closed-loop error, and nobody calibrates on recall-forcing text.

Strongest baseline to beat: GGA@44+PW-S8 with two-stage DP and FP16 pivots, at the same budget and the same PW codec. Also report a DAMP-style decay-risk arm. Include a retrieval/name-recall endpoint, since GGA reports none.
```

Sources:
- [GGA+PW, arXiv:2610.39931](https://arxiv.org/html/2610.39931): read up to character 100,000 of 121,439; the end of the page was not read
- [DAMP, arXiv:2608.27513](https://arxiv.org/html/2608.27513)
- [Joint KV/state, arXiv:2611.38968](https://arxiv.org/html/2611.38968)
- [STEPQuant, arXiv:2609.38169](https://arxiv.org/abs/2609.38169): abstract only
- [Corrected Fisher, arXiv:2612.12939](https://arxiv.org/abs/2612.12939): abstract only
- Seen only in search listings: [PM-KVQ](https://arxiv.org/pdf/2505.18610), [InfoQ](https://arxiv.org/html/2508.04753v1), [GAMMA](https://arxiv.org/pdf/2605.18475), [LinQuant](https://arxiv.org/pdf/2610.39418), [DASC](https://arxiv.org/pdf/2608.30386)
