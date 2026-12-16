# E-0128 p52 — State bit menu {2,3,4,8} vs {2,4,6,8} (3-bit state, no 6-bit)
GPUs: gs15 GPUs as they free from p51 (p51wall.sh / p51 workers hold 0,1,2,4,5,7 until ~23:30 KST; take a GPU only when < 100 MiB twice 40 s apart and no p51 shard is unclaimed); never 3, 6. Executor: sonnet. Budget <= 8 GPU-h. Write results/probes/p52.md (Korean, paired SE) + report.md p52 section; jobs lines (launch with eta, end "status":"done").
Contrast: kind state bit menu. Same as p50 DG/D (Eq. 8 cost from calib119 on WikiText-2 train 32 x 2048, GGA+PW codec with PW queue, K3 KV, W4 model, MATH p12 dev, seeds 6-9, one 480-row job per arm, p12acc pipeline) except the state width menu.
Decision already made (DEC-1216-l): state widths capped at 8 bits. User question now: can the menu be {2,3,4,8} (add 3, drop 6)?
Do:
1. Codec check (no GPU-heavy work): does the GGA+PW state codec (STEP fit + packing, the fq125 path used by run131.py) support 3-bit state? If not, say exactly what is missing and stop after step 1 with the estimate of the change; do not edit shared code others run (copy into E-0128/code).
2. Eq. 8 costs at width 3 (calib119 with WIDTHS incl. 3, same calibration sample as calib118 / DG82); report median cost per width and whether cost(3) lies between cost(2) and cost(4) for every head.
3. Plans at state 7 MB and 9.09 MB (bytes within 0.2 %), head DP and group DP (as p50 D/DG): menu A = {2,4,6,8}, menu B = {2,3,4,8}. Width histograms.
4. Accuracy seeds 6-9 (one job each): the menu-B plans (4 jobs); menu A reuses P50D7, P50DG7, and for 9.09 MB P39DG6 (group); build + run menu-A head plan at 9.09 MB too (D9p09 exists in results/p50plans). Paired B - A per budget and granularity; each line "differs: menu only; same: ...". Cap-hit, measured mean peak MB.
