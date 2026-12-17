# E-0139 p1 — First test step 0 (batch 261217-2354-req-KSlo K2): does exact codec replay change which GDN heads are expensive at 2-3 bits?
Basis: review scouts/261217-2354-req-KSlo/gate_claude.md
Follows: Claude gate K2 design step 0 + Codex gate K2 missing fact (item inventory).
Analysis: K2 claims per-token deterministic rounding can stop delta-rule erasure (a stale value survives: equal contraction and
equal MSE give a 0 or 1-cell residual depending on the rounding boundary), so a head's price must come from exact codec replay,
not the one-step rounding residual. Claude gate: replayed residuals already include stuck cells, so if replay does not move the
head ranking at 2-3 bits relative to one-step residuals, the overwrite account adds nothing to long-trace pricing -> stop.
Derivation: none — step 0 is a measurement of whether lht1's xi_s (one-step) and the replayed xi_s differ in rank; lht1
review_1 A4 prescribes the exact replay.
Stop if: Spearman(replay price, one-step price) over all 768 heads >= 0.95 at both 2 and 3 bits AND no layer band has its top-20%
head set changed by > 20% -> stop, write the finding, no stage 1.
Executor: sonnet. Budget <= 2 GPU-h, gs15 lanes not held by E-0138 runs (read experiments/E-0138/jobs.jsonl; never GPUs 3, 6).
Setup check: measured path = deployed path (W4 AWQ, K3 KV, GGA+PW codec WITH PW, decode cadence); ref vs ref = 0.
Work:
 1. On 8 of the 24 p76 traces (gs15 E-0128 p76/c24_traces.json), record per GDN head the inputs (a, b, k, v, q) under the
    reference run; replay each head's state through the exact GGA+PW codec at widths 2 and 3 (scale choice, clipping, PW FP8
    queue, eviction) and take xi_s = stored - exact; also the one-step residual (round(S_ref_t) - S_ref_t).
 2. Price both with the same read projection (sum over t of ||q_t^T sum_s propagated xi_s||^2 under the reference gates/erasure,
    lht1 C_T at T = trace length, no downstream term) -> two 768-head prices per width.
 3. Report Spearman per width, per layer band (0-5, 6-11, 12-17, 18-23), top-20% set overlap; count of stuck cells (replay
    residual not decaying after an overwrite of the same key direction) per head.
 4. CPU: untouched MATH item inventory: MATH-500 + other MATH test items minus every item in any calibration, selection, dev
    or verdict manifest of E-0118..E-0139 (list the manifests read); report the count.
Write results/probes/p1.md (Korean) + report.md; answer first; differs/same per comparison. Commit.
