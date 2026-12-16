# E-0128 p48 — Why does the one-score joint plan lose at 72 MB (and 93 MB)? Separate KV from state, test a 3-bit KV floor
GPUs: gs15 GPUs 0, 1, 2, 5 (check < 100 MiB at each start); 4, 7 = PI seed 14-17 replicas (P47AQJ82s14, P47DG14; do not touch); never 3, 6. Executor: sonnet. Budget <= 10 GPU-h. Write results/probes/p48.md (Korean, paired SE) + report.md p48 section; jobs lines (launch with eta, end "status":"done").
Contrast: kind diagnosis + joint selection. Same as p47 in everything (128-window WikiText-2 sample p47/, its unit tables, p47plans.py, run131.py, p12acc pipeline, seeds 6-9, 480-row jobs) except what each cell names.
Already measured (results/probes/p47.md; Codex reading process/readings/E-0128-p47/reading.md): AQJ82s 80.8 vs DG82 78.5 (+2.4±1.3 over 8 seeds, peak 75.1 vs 77.9 MB); AQJ72s 69.8 (peak 73.2 MB, 9/16 KV units at 2 bit) vs JG72 76.9 (70.5 MB) -7.1±1.75; AQJ93s 76.0 (89.5 MB) vs D93 79.2 (91.2 MB) -3.1±1.9. Unit sums over-predict whole JSD at stride 128 (0.61-0.76) and under-predict at stride 1 (1.06-1.46). The 72 MB loss changes KV widths, KV placement, state widths and state bytes together: not yet attributed. Stride 1 needs <= 32 windows per request (index assert above 32).
Known pitfall: p12/p12acc.sh exits 1 after a SUCCESSFUL job; launch ONE tag per docker exec -d. Do not edit p12acc.sh.
Comparison rule: every comparison line states "differs: ...; same: ...".
Plan: one call.
Do:
1. Whole-plan JSD (stride 128 and stride 1, 128 windows, paired SE) for the existing plans JG72, D93, G82, DW82 (AQ82s/AQJ*/DG82 already measured in p47). Then Spearman / Kendall of whole JSD (each stride) vs MATH accuracy over all 9 arms, and say which arms JSD mis-ranks.
2. Swap cells at 72 MB (one factor each): X72kv = KV plan of AQJ72s + state plan of JG72; X72st = KV plan of JG72 + state plan of AQJ72s. Whole JSD at both strides + measured peak MB.
3. KV-floor plans: rerun the p47 joint DP with KV width 2 removed (KV >= 3 bit) at the measured-peak budget of JG72 (A72f3) and of D93 (A93f3); report widths and bytes; whole JSD at both strides.
4. Accuracy seeds 6-9, one job per arm, one GPU per arm: X72kv, X72st, A72f3, A93f3. Paired vs P46JG72, P47AQJ72s, P46D93, P47AQJ93s; cap-hit; measured mean peak MB.
5. Read: which component carries the 72 MB loss (X72kv vs X72st vs JG72 vs AQJ72s, a 2x2); does the 3-bit floor recover the joint plan at 72 / 93 MB (A72f3 vs JG72, A93f3 vs D93, at stated measured peaks); does stride-1 whole JSD rank arms better than stride-128.
