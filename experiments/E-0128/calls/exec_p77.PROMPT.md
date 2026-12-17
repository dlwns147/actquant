# E-0128 p77 — Gradient (Eq. 8, writeback adjoint) state costs on LONG reasoning traces: all heads x widths in one pass
Basis: reading process/readings/E-0128-p76a (its next stops full-grid measurement: "3/6비트 전수 측정과 미측정 폭 보간에는
예산을 쓰지 않는다"); user 12-17 23:0x: "그걸 다재려하니까 오래 걸리지 ... 그게 현실적이라 생각해?" (forward JSD per head x width
on long traces = 16 GPU-h per width, not realistic). PI stopped p76's width-2 grid after layers 0-5 (192 heads measured).
Why gradient: Eq. 8 costs come from one forward + adjoint backward per window for ALL heads and widths, and the adjoint
carries an error's effect through the recurrence to every later token (p29: Spearman 0.93 with head memory length). Its
weakness is the calibration text: WikiText 32 x 2,048 cannot see error that persists beyond 2K, where the plans separate
(p72, p76: H7 vs DB7 diverge after 2K, grow to 16K).
Executor: sonnet. Budget <= 8 GPU-h. Lanes: gs15 GPUs < 100 MiB twice 40 s apart (p76 layers 0-5 finish ~23:40 on 0,1,2,4,5,7;
never 3, 6). Rules: no stride 1; no groups; no bench data in calibration; never a quantized base; bits/value.
Code: E-0118 calib118.py (copy of E-0109 calib_gga_b.py: WikiText-2 32x2048, writeback adjoint, Eq. 8 per-head cost matrix).
Copy it; change ONLY the calibration text: the 24 p76 DeepScaleR reference traces (gs15 E-0128 p76/c24_traces.json: prompt +
fp32-state W4 K3 generation, up to 16,384 tokens). Model/teacher, widths, cost formula as calib118 (state what it uses for
weights and KV; if it differs from W4 + K3, run both the calib118 setting and W4 + K3 if cheap and say which DP uses).
If the backward over 16K tokens does not fit, chunk the adjoint (truncated backward in segments with the carried state
gradient passed between segments, NOT a shorter window) and say how; profile first and state the wall-clock.
Checks: (a) re-run calib118 unchanged on WikiText and reproduce the stored E-0118 cost matrix (rank corr > 0.99);
(b) Spearman of the long-trace gradient 2-bit costs with p76's measured 2-bit long-trace JSD costs (layers 0-5, 192 heads,
p76/cells_c24_wA*), next to the WikiText gradient's Spearman with the same; (c) per layer band, cost share vs WikiText Eq. 8.
Plans: head DP (results/p69 mkp69dp.py / p76 mkp76dp.py, menu {2,3,4,6,8}) at 4.45 and 5.78 bits/value; width changes vs DB7
(WikiText gradient) and HG7 by layer. Whole-plan long-trace JSD (p76 harness, 24 traces) of the new plans vs H7 / DB7 / HG7.
Accuracy: the held-out set mathheld76 (120 MATH-500 items, never used for a choice) with p76's chain code/p76/p76chain2.sh
pattern, K3, seeds 6-9: new plan vs DB7 vs HG7 at 4.45 bits (paired per item), and at 5.78 vs DB9; cap-hit rate per plan.
Freeze the plans before opening the held-out items.
Write results/probes/p77.md (Korean) + report.md p77 section; answer first; differs/same per comparison. Commit.
