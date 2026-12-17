# E-0139 p2 — nsm1 A7 check: are same-layer width exchanges decided by local replay differences, or do cross terms through o_proj flip them?
Basis: review process/derivations/nsm1/review_3.md (verdict valid, predictive not ready; open[0] = A7, its cheapest check verbatim below).
Follows: nsm1 review_3 `open` A7 cheapest check; E-0138 p3 reading `next` (sign guarantee for same-byte same-layer two-head exchanges).
Differs from p1: adds width 4, stores per-head layer-output error vectors (not only scalar prices), one layer; one paired-JSD confirmation.
Already measured: results/probes/p1.md (E-0139 p1: exact replay vs one-step prices, global rho 0.95, band 6-11 top set 28-33% changed; replay price 0.4-0.7% of one-step) — scalar head prices only; leaves open whether cross terms between heads flip a same-layer exchange.
Grounding: none — this measures an assumption (A7) of the reviewed derivation nsm1; theory is the derivation itself.
Analysis: nsm1 prices a head-width choice by its exact-replay local cost; summing heads through o_proj creates cross terms
between heads' output errors. If, for exchanges p3 found disputed between plans A and C, |interaction + background cross term|
is small relative to the solo margin, a same-layer exchange can be decided by local replay differences (A7 holds there);
otherwise every exchange must be judged by whole-plan JSD and the scalar-to-matrix ladder cannot pick plans.
Derivation: nsm1 A7 (same-layer transition incl. cross terms).
Prediction: ratio (interaction + cross) / solo margin < 0.3 for >= 70% of 3<->4 exchanges in a mid layer; larger at 2<->3.
Stop if: ratio < 0.3 for < 50% of the listed exchanges -> A7 fails in this layer: write it, no paired-JSD step.
Executor: sonnet. Budget <= 0.5 GPU-h on gs15 GPU 3 only (check `nvidia-smi --query-compute-apps` first; no co-location).
Setup check: with all heads at one width, the summed per-head output errors reproduce the layer's total output error (rel < 1e-3).
Work:
 1. Reuse the p1 harness (code/*139.py, 8 p76 traces, exact GGA+PW codec replay). Add width 4. Pick one layer in 7-23 holding
    the most A-vs-C disputed 3<->4 exchanges in process/derivations/nsm1/facts/E-0138-p3.md (state its choice); if the facts
    do not list exchanges, take the 20 same-byte two-head exchanges with the largest |solo margin| at A's layer total.
 2. For every head and width {2,3,4} store the per-token layer-output error vector e_h,w = o_proj-mapped (emitted read - fp32 read).
 3. For each exchange (h1: w->w', h2: w'->w, same bytes): solo margin = sum_t ||.||^2 differences of each head alone; interaction =
    the exact squared-norm change of the summed error minus the solo sum; background cross = cross terms with the other heads'
    errors at the plan's widths. Report the ratio distribution per exchange type (3<->4, 2<->3).
 4. If Stop-if not hit: take the exchange with the smallest ratio and largest margin; one paired whole-model JSD on 4 p76 prefixes
    (128-token chunked, real cache path) for both orders; report sign agreement with the local prediction.
Write results/probes/p2.md (Korean) + report.md section; answer first; differs/same per comparison. Commit. Clean temp files.
