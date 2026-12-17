# E-0128 p71 — Why does the head-cost plan fail at 4.45 bits/value (H7) but not at 5.78 (H9)? Diagnosis, not a patch
User (12-17 18:2x, G-61): "그니까 왜 굳이 그렇게 해야 하는데? head 단위로 안된 이유를 분석해야지". Report state budgets as
bits/value (D-130: 7.00 MB = 4.45 bits, 9.09 MB = 5.78 bits). Rules: no stride 1; JSD only; never a quantized base.
Executor: sonnet. Budget <= 4 GPU-h. Lanes: gs15 GPUs free at launch (check < 100 MiB twice; never 3, 6; p70 may hold 5/7).
Write results/probes/p71.md (Korean) + report.md p71 section. Answer first, one line per hypothesis: supported / refuted /
open, with the number.
Facts: MATH p12 dev, K3, seeds 6-9: H7 (p69 fp32 single-head costs, head DP) 37.9, HG7 (same ranking, per-group sums
rescaled to p65 group costs) 53.5, DB7 (Eq. 8 gradient head DP) 46.7; at 5.78 bits H9 78.1 ~ DB9 79.0, HG9 73.3. p69 costs:
W4, fp32 compute, one head quantized vs same-path unquantized reference, 64 WikiText windows x 2048, stride 128.
Hypotheses to test (each with its own measurement; no attribution without it):
 H-a  allocation shape: H7 puts many more heads at 2 bit / starves some layers. Measure: width histograms and per-layer
      mean bits of H7, HG7, DB7, H9, DB9 (bits_*.npy in results/p69/dp and the p52 plans); heads where H7 is 2 bit and
      DB7 / HG7 >= 4 bit - which layers, and their p69 cost rank.
 H-b  cadence: stride 128 under-prices 2-3 bit heads (deployed decode re-rounds every token, PW queue 8). Measure in the
      p69 fp32 harness: 48 heads (2 per layer, include the heads from H-a) at widths {2,3,4,8}, stride 128 vs stride 16
      (and 32): cost ratio s16/s128 by width; does it grow as width falls and does it change the ranking (Spearman)?
 H-c  interactions: unit sums mis-price a whole low-bit plan. Measure whole-plan JSD (same harness, stride 128 and 16) of
      H7, HG7, DB7, H9, HG9, DB9 vs the sum of their unit costs; does whole-plan JSD order match the accuracy order
      (H7 < DB7 < HG7 at 4.45 bits)?
 H-d  proxy: WikiText JSD vs MATH. If whole-plan JSD of H7 is LOWER than DB7 / HG7 yet its accuracy is lower, the proxy
      fails at low bits; then read the generations (pu_P69H7 vs pu_P69HG7 on gs15 E-0132/acc52): cap hits, repetition,
      answer length, which items flip.
Use prefix reuse; 64 windows; profile first. End with: which hypothesis explains H7, and the head-level fix it implies
(e.g. price at the deployed cadence, add measured pair terms) - no group rescaling unless the data say so.
Rules: no filesystem-wide grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN; kill exact PIDs; own new logs;
stage only inside your scratchpad or stream files; delete own temp files.

## User rule (12-17 18:3x, G-62 "왜 계쏙 group 을 쓸려고하는거임대체:?"): no head groups anywhere - no group costs, no
group rescaling, no group DP. HG7 is only a data point to compare against; every proposed fix is head-level.

## Note (PI, 12-17 18:5x; user asked "1536을 한번에 넣나?")
Logs show step 1 = the whole 1536-token prefill in one chunk (thr 0, 49152 tokens / 32 reqs), then 128-token chunks: a
cell's head is quantized only ~5 times per window (after the prefill, then every 128 scored tokens). Deployment decode
re-rounds the state every token (PW queue 8). In H-b, also vary this: (i) prefill split into 128-token chunks with the
state quantized at each boundary, (ii) scored region at stride 16 and 32 - report how many quantization events each
setting has and the cost ratio by width. Confirm the step structure from the harness, do not assume it.
