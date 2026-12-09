# E-0073 — feasibility check for C-0156 (stopping-decision sensitivity as a hybrid allocation score)
kind: feasibility (PARK; no win / kill predictions; not a result on C-0156). Where: gs15 GPUs 4, 5 (idle); <= 8 GPU-h.

## What this check measures (development data only: GSM8K TRAIN items and the dev traces of earlier experiments)
1. Reference traces: Qwen3.5-4B BF16 thinking traces that CLOSE (</think> then answer) on GSM8K-train items (E-0067's
   fp dev outputs, 8K; add E-0066 4B BF16 sample outputs if needed); closing position c = the </think> token.
   Comparison positions: length-matched ordinary late positions (same relative depth, no stop token within +-16).
2. Arm-level validity (Claude): for every quantized arm already run on 4B with dev outputs (E-0067: gga-rtn, gga-weyl,
   gga+pw-rtn, gga+pw-weyl, pace48; E-0064 dev arms if available), teacher-force the BF16 closing traces through the arm
   and compute S_stop = mean drop of log p(</think>) (and of its margin over the best competitor) at c, and S_ord = the
   same KL / NLL change at ordinary positions, plus whole-trace NLL change. Across arms: does S_stop predict the arm's
   measured cap rate beyond whole-trace NLL change (rank correlations, partial correlation; n arms is small — report
   the numbers, no test)? Split-half reliability of S_stop over traces (64 and all available).
3. Pick change (Codex): per component class (GDN state per layer group, attention-layer KV per layer, weight groups:
   attention / GDN projections per layer group) and per option of the E-0068 / E-0067 menu (state: RTN8, PACE48, GGA+PW;
   KV: KIVI 2 / 4 / BF16; W: AWQ+GPTQ W3 / W4 / BF16), measure S_stop and S_ord when only that component is quantized
   (teacher-forced, one forward pass per trace). Solve the same knapsack at one peak-memory cap (4B, 16K context,
   batch 1, E-0068 memory model) with S_stop and with S_ord as costs: do the picks differ, and in which components?
4. Cost: forward passes per component-option; projected GPU-h for a 300-item 16K verdict of 3 picks.

## Decision after it
A prereg for C-0156 is written only if (a) the picks differ at the cap (else C-0156 retires: paired effect exactly 0),
(b) S_stop's split-half reliability >= 0.8 at the trace count used, and S_stop orders arm cap rates at least as well as
whole-trace NLL change, (c) the verdict fits <= 40 GPU-h.
