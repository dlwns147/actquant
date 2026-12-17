# E-0143 p1 — STB-M1: fit stb1's per-region growth constants and the rival's contraction constants on NON-held-out heads (derivation obligation)
Basis: review process/derivations/stb1/review_2.md (verdict gap; predictive not ready: "No l+/- or J_max/s_min is fitted on non-held-out W4 heads at 2-3 bits"); the measurement is stb1's own obligation "단일 최소 측정 STB-M1" (process/derivations/stb1/derivation.md, obligations[0], read it in full).
Follows: stb1 obligation STB-M1 and its A2 homogeneity check (same first group).
Differs from p1-p4: per-token radial-growth aggregates (no full states), widths 2/3/4, all non-held-out heads; held-out heads excluded.
Already measured (E-0139, harness to reuse: experiments/E-0139/code): experiments/E-0139/results/probes/p1.md (replay vs one-step prices, widths 2-3), p3.md (4 heads diverge under replay), p4.md (continuous replay, L21 h1/h29 widths 4/6, V/U/C^W) — none records the per-token radial quantities stb1 needs.
Grounding: none — an obligation measurement of the reviewed derivation stb1 (user D-138: experiments the modeling needs).
Analysis: stb1 certifies a (head, width) cell safe / exceed at T = 4,096 / 16,384 only when its per-region bounds on relative log growth are narrow enough (stage 1: Delta-l or (L+ - L-)/P below 5.62155e-4 at 4,096, 1.40539e-4 at 16,384). Without fitted constants every cell is undecided under both stb1 and the rival.
Derivation: stb1 (STB-M1; A2, A3, A4).
Prediction: on L21 h1/h29 at widths 2-4 at least one region is narrow enough to decide (stb1's stage-1 outcome); if none is, the feature set is insufficient for ex-ante classification.
Stop if: stage 1 (L21 h1/h29, one trace, 4,096) shows no region narrower than the threshold under both the independent token-range sum and the joint block region -> stop, report "features insufficient", no stage 2.
HELD-OUT RULE: never replay, record or look at heads (19,14), (19,15), (22,16), (22,17) in this probe. They are scored later on other traces.
Executor: sonnet. <= 3 GPU-h on gs15 GPUs (any; check `nvidia-smi --query-compute-apps` first; no co-location).
Setup check: (a) width 32 replay matches the reference state (as p4); (b) A2: in the first group, Q_w(gamma Z) vs gamma Q_w(Z) and the real max/min restored values with fq125.py's _half, column-scale recomputation, FP8 restore and queue flush.
Work:
 1. Stage 1: L21 h1 and h29, widths 2/3/4, one existing calibration trace (p76 non-benchmark), continuous replay with the real GGA+PW queue path (E-0139 p1/p4 harness), to 4,096. Record per token the quantities listed in the obligation (r_0, ||S_{t-1}||, ||S_t||, ||X_{t-1}||, ||Y_t||, ||X_t||, ||J_t||^2, <Y_t,J_t>, a_t, beta_t, phase, features p_t, q_t, d_t, scale ranges, queue norm ratio; J_G, J_P, J_N, J_num signed radial parts).
 2. Stage 2 (if not stopped): the same for all 764 non-held-out heads at widths 2/3/4 on the 24 p76 traces, each to its real length (<= 16,384; never repeat short traces). Aggregates per trace and region: min/max l, relative log growth over blocks of 8 and 16, alpha = max a_t, J_max, s_min, e_0, realized R_T.
 3. From these: stb1's per-cell decisions (safe / exceed / undecided) at 4,096 and 16,384 for every measured cell, and the rival's contraction bound J_max/(1-alpha)/s_min on the same cells; count where they split. Even/odd trace split for A6.
Write results/probes/p5.md (Korean) + report.md section + a compact npz of per-cell aggregates (path in report). Answer first; differs/same. Commit. Clean temp files.
