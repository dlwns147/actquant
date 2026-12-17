# E-0128 p75 — Head state costs measured with K3 KV ON (the deployed condition), head DP, accuracy
Why (p73, results/probes/p73.md): HG7's +15 over H7 at 4.45 bits/value comes from layers 10-17 (H7 with layers 10-17 from
HG7 = 55.8 vs H7 37.9, +17.9±2.2; layer 0 swap 32.5). The p69 head costs under-price layers 12-17 because they were measured
with KV OFF: with K3 on, layers 0-11 state costs shrink (x0.15-0.30, masked by KV noise) while 12-23 stay (band ratio
w2 4.7, w3 10.0); stride 16 alone changes all bands uniformly. Deployment runs K3 KV, so the head costs must too.
Groups stay rejected (G-62): no band / group rescaling (HK7 was band rescaling - not a method). Measure every head directly.
Executor: sonnet. Budget <= 16 GPU-h. Rules: JSD only; no stride 1; never a quantized base; bits/value in reports.
Lanes: gs15 GPUs < 100 MiB twice 40 s apart (2, 4, 7 free now; others free up as p72 / p74 end); never 3, 6. Use every free
GPU in parallel (split heads across processes; several processes per GPU if memory allows and s/cell improves - measure).
Harness: code/p73/strided128_p73.py (KV-on PLAN cells; cost = head cell - KV-only cell, paired per window) - reuse, do not
rebuild. Setup checks in ONE smoke before the grid: ref vs ref = 0; KV-only cell vs itself (two runs) ~ 0; widths monotone
> 2 SE on 4 heads in layers 0 and 14; s/cell profiled, processes per GPU chosen, grid wall-clock stated; and list every
step of the deployed path (W4 AWQ, K3 KV, state codec GGA (+PW in decode), compute dtype) vs the harness, naming each
difference (PW: the harness has none - p74 is fixing that; note it, do not wait for it).
Grid: stride 16 (more decode-like; p71 shows rank unchanged vs 128 but K3 interaction may not be), 32 windows; if SE of the
KV-subtracted 2-bit cost is above half the median cost, go to 64 windows for the noisy layers only. Stage: width 2 for all
768 heads first; then widths 3, 4, 6 only for heads whose 2-bit cost > 2 SE; others priced at 0 above 2 bits (say so).
Then head DP (p69 code mkp69dp.py, menu {2,3,4,6,8}, 8 = 6-bit cost floor) at 4.45 and 5.78 bits/value (state bytes
6998368 / 9.09 MB as p69). Report width changes vs H7 / HG7 / P73HX1017 by layer.
Accuracy: MATH p12 dev, K3, seeds 6-9 and 10-13 (code/p52acc.sh + p52/accjobs.txt) for the 4.45-bit plan, seeds 6-9 for 5.78;
paired vs DB7 (gradient), HG7, HX1017, H7 and DB9 / H9. Also report the cap-hit rate per plan (p71: H7 0.60, DB7 0.51, HG7 0.44).
Write results/probes/p75.md (Korean) + report.md p75 section; answer first; differs/same per comparison.

## PI addendum (12-17 20:1x; apply at the accuracy step)
Codex reading (process/readings/E-0128-p71p73/reading.md) asks for a 2x2: head DP from KV-OFF costs (p69, = H7) vs head DP
from K3-ON costs (this probe), EACH run under K3 KV and under unquantized (bf16) KV, same state bytes, on MATH items not
used so far (not p12 dev seeds' items if a held-out set exists: items/ in E-0132; say which). Primary: per-item paired
difference and the difference of differences. User (G-67): the final KV is not fixed at 3 bits.
Also price an error-lifetime baseline (STEPQuant arXiv:2609.38169 / LoReS arXiv:2611.01864 style: per head effective
memory 1/(1-a) from the GDN gates on the calibration windows) and report its Spearman with your K3 costs per layer band.
