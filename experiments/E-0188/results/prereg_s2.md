# E-0188 step-2 pre-registration addendum (review v2, "taken all"; frozen before any step-2 GPU output; code sha256 in results/prereg_s2_code.sha256)

## A. Funded all-head sidecar test (forced window, KL screen only; not an accuracy claim)

Question: at exactly the HX1017 budget, does spending 399,360 B on the value-side 8-bit sidecar SC8c (m = 4, basis L_c frozen from
calibration, on all 768 heads) beat spending the same bytes on state width?

Widths (code/alloc188s2.py -> results/s2/alloc188s2.json, _bits.npz; plan files by code/mkplan188s2.py on gs14, plans188s2.json):
- Price: p69 (E-0128 costs69.npz: measured single-head next-token JSD vs the fp32-state reference, one head at width w, all others fp32;
  clipped >= 0, isotonic in width). It is the ONLY per-head width price on record. E-0187 found the exact DP on p69 reproduces E-0128 H7
  (3/768 heads differ; here DPF vs H7 = 3 heads), and H7 lost 18 pp of accuracy to HX1017 (p73 37.9 vs 55.8 %): p69 is not accuracy
  evidence, and a DP(p69) plan carries H7's structure, not HX1017's accuracy-selected layers 10-17.
- DP: E-0187 alloc187.dp (exact multiple-choice knapsack in 256-B units), byte copy (md5 ccfeae04...).
- DPF = DP at 6,997,856 B (140 heads differ from HX1017: 60 up, 80 down). DPR = DP with 399,360 B = 1,560 units withheld: width ledger
  6,598,496 + sidecar 399,360 = 6,997,856 (slack 0); 162 heads narrower than HX1017, none wider; DPR <= DPF elementwise (149 heads narrower).
  p69 cost (e-6): HX1017 1970, DPF 1687, DPR 3250 (1.65x HX1017).
- HXG (the incumbent's greedy allocator from HX1017 at the same reduced budget) differs from DPR in only 14 heads: NOT run (redundant).
- Runtime bytes per row predicted on the CPU from the engine's own layout class (gdn126.Lay) and re-measured by every GPU job from the
  allocated tensors before the first step (br188s2.alloc_report; the job aborts on a mismatch): HX1017 state 5,375,744 + PW queue
  1,622,016 = 6,997,760 (= ledger - the 96 B ledger constant, E-0187 r10); DPF 6,997,760; DPR 6,598,400 + packed sidecar tensors
  399,360 (int8 [H, K, 4] + fp16 [H, 1, 4] per layer, per row) = 6,997,760. Not counted on either side (identical for all arms): the d170
  encode counter TT (4 B/row) and the ls126 fp32 harness slab (harness only, not deployed; listed in info.json).

Sidecar under the reduced widths: hook188s2 kind SCP = the stage-1 SC8c recurrence and read (lib188.sidecar_step / sidecar_corr) with
M stored packed (int8 codes + one fp16 scale per column; unpack(pack(M)) == lib188.q8(M) bitwise, test188s2 S2), quantised already at
its t0 initialisation (stage-1 kept the fp64 M0 for one step; pack_init=False reproduces stage-1 SC8c bitwise, S1). 8-bit realisability
is re-checked under DPR by the ideal fp64 row SCI.

Rows and jobs (specs by mkspecs188s2.py; histories = the stage-1 8 T + 8 S eval histories, same prompts, forced tokens, seeds, t_b 1024,
W 256): s2HX_<w> (plan HX1017: R0 = arm 1, EX [saves its log-probs], SCP = HX1017 + sidecar unfunded diagnostic), s2DPF_<w> (R0 = arm 2,
EX), s2DPR_<w> (R0 = arm 3, EX, SCP = arm 4, SCI). Eager engine in every job.

Measure: damage D(arm) = window mean of KL(ref || arm). PRIMARY ref = the same job's EX (stopq at t_b under the same plan): the window
damage from the plan's own boundary state (stage-1 convention). SECONDARY ref = the HX1017 job's EX (saved fp16 log-probs; E-0187
convention), which additionally charges a plan's different prefix to it. Paired history bootstrap (10,000, seed 0) within stratum.

Contrasts (positive = first-named damages less): CB = 4-3 = D3 - D4 (correction benefit); DD = 2-3 = D3 - D2 (donor damage);
EXg = 4-2 = D2 - D4 (the exchange, = CB - DD); INC = 4-1 = D1 - D4 (funded plan vs incumbent); also 2-1, 3-1, HXsc = D1 - D(HX+SCP),
R8 = CB / (D3 - D(SCI)), CB / D3 vs HXsc / D1.

Decisions (code/ana188s2.py; primary ref; both strata unless stated):
- RETIRE (the correction collapses at the reduced widths): CB CI lo <= 0 in either stratum -> retire this configuration.
- ADVANCE: EXg CI lo > 0 and INC CI lo > 0 in both strata, and the secondary ref gives the same sign of the EXg and INC means in both
  strata -> accuracy (fresh MATH + Zebra free generation at equal bytes) and throughput (packed peak bytes, op counts, comparative tok/s).
  Same CIs but a secondary sign flip -> INCONCLUSIVE_reference_sensitive (no advance, no claim).
- SELECTIVE: not RETIRE and EXg CI hi < 0 in at least one stratum (donor damage dominates) -> next question: selective funding with
  calibration-only, width-conditioned prices.
- EXCHANGE_NOT_INCUMBENT: not RETIRE, EXg CI lo > 0 in both, INC not established -> no advance; reported as such.
- INCONCLUSIVE otherwise: no directional claim.
- 8-bit realisable under DPR iff R8 >= 0.8 in both strata. Reproduction check: |D1 - stage-1 R0| per history (batch composition
  differs, so not bitwise) and HXsc vs stage-1 SC8c dKL (differs by the packed init only).

Predictions (mine, before data; stage-1 numbers: KL(R0) 0.0242 T / 0.0186 S, SC8c dKL 0.0073 / 0.0053 = 0.30 / 0.29 of R0):
- D1 reproduces stage-1 R0 within 0.001 per history; HXsc dKL 0.0065-0.0080 T.
- 2-1 small (|.| < 0.003); DPR narrows 162 heads at 1.65x p69 cost (E-0187: 305 heads at 4.3x raised common-ref KL from 0.021 to 0.075 T),
  so DD = 2-3 > 0, about +0.005 to +0.012 T (primary); CB about +0.008 to +0.012 T (the sidecar's relative benefit stays ~0.3 of R0 damage
  and DPR's R0 damage is larger); EXg near 0 (|.| < 0.005); INC near 0 or negative. Most likely verdict SELECTIVE or INCONCLUSIVE; ADVANCE
  < 20 %. R8 >= 0.9.

Cost: per stratum one worker with 2 gs14 L40S GPUs (s2HX first, then s2DPF / s2DPR in parallel): ~25 min wall, ~0.6 GPU-h; both strata
~1.2-1.5 GPU-h; smoke ~0.3 GPU-h.

## B. Bounded-state QERA replay (one calibration history; a gate, not a sweep)

Question: does stage-1's ObQ gain (0.89 / 0.85 of F, with a DENSE accumulated correction D_t = A_t D_{t-1} - dE_t, hook188 l.250-252, 361)
survive when the accumulated correction itself is held at rank 2 or 4 with fp8 factors and the read estimator is funded?

Design (code/hook188b.py, br188b.py, mkspecs188b.py; job b188 = calibration history c010 T, never scored in stage 1, t_b 1024, W 256, forced;
13 rows): R0, EX, ObQ (stage-1 dense row, record queries), ObQo (dense, Omega_bar from the row's OWN past-64 query ring), B2f / B4f (rank
2 / 4, plain truncated SVD of A D^b + (-dE) each write, fp32 factors), B2 / B4 (fp8 e4m3 factors, P per-column and C per-row fp32 scales),
B2w / B4w (fp8, Omega_bar-weighted truncation = the QERA criterion applied to the accumulated D), B2o / B4o (fp8, plain truncation, dE from the
own-query ring: the fully funded deployable variant), SC8c (stage-1 sidecar, same-history per-byte reference). Each bounded row carries a
dense shadow of its own dE sequence: retained read content 1 - ||G (D^s - D^b)||^2 / ||G D^s||^2 over the 64 recorded future reads, retained
Frobenius content, truncation loss share.
Bytes per value head: dense D fp32 65,536 (bf16 32,768); rank-r fp32 factors 1,024 r; rank-r fp8 factors 264 r (528 / 1,056); own-query
ring 64 fp16 queries per key head = 16,384 B = 8,192 per value head (two value heads per key head). Funded bytes = factors + ring.
Measures: dKL(row) = KL(R0) - KL(row) (window means); /ObQ ratios; moving-block bootstrap over steps (16-step blocks) as a descriptive interval
(one history: not a population CI).
Gates (code/ana188b.py): RETAINED iff dKL(B4o) >= 0.7 dKL(ObQ). A full funded QERA sweep is allocated iff RETAINED and max over B2o / B4o of
dKL per funded kB > SC8c's dKL per kB (520 B) on this history. Otherwise QERA stays gated, with the reason named (rank bound: B4f < 0.7 ObQ;
fp8: B4 < 0.7 B4f; estimator: B4o < 0.7 B4; or estimator bytes).
Predictions: B4f retains 0.4-0.7 of ObQ's dKL (stage-1 mObQ, energy-capped QERA, kept only 0.31 / 0.26 of F vs ObQ 0.89 / 0.85); B2f < B4f;
fp8 costs < 10 % (B4 / B4f > 0.9); B4w >= B4; ObQo ~ ObQ (own queries ~ record queries in a forced window); per funded kB every QERA variant
loses to SC8c by > 5x (the 8 KB query ring alone is 16x the sidecar) -> no sweep.
Cost: one job ~12 min on L40S (~0.25 GPU-h); smoke b188sm (W 32) ~5 min.

## Tests (CPU, before any GPU run)
results/tests/test188s2.log 18/18 PASS (S1-S6: packed sidecar == stage-1 SC8c bitwise, ideal == SCc, pack == q8, 399,360 B runtime tensors,
plans within budget and DP <= greedy, scorer recovers planted contrasts and reaches every verdict branch).
results/tests/test188b.log 18/18 PASS (B1 truncations == exact SVD / QERA optimum; B2 rank-64 bounded row == dense ObQ row; B3 own ring ==
record -> ObQo == ObQ bitwise; B4 no future leak; B5 fp8 bound and byte ledger; B6 rank-2/4 rows run).
