# E-0128 p50 — State contest over budgets: GGA+PW rule vs our gradient DP (head / group), K3 KV, matched jobs
GPUs: Slurm shared pools first (aqrl_* jobs; A100-80GB/H200 QOS add_hpgpu excluding n65,n84,n49,n80,n60, or RTXPro6000; 4 CPUs/GPU; no --time) if the p12acc pipeline runs there; otherwise gs15 GPUs as they free (p49 holds 0,1,2,4,5,7; never 3, 6; check < 100 MiB at each start). Executor: sonnet. Budget <= 20 GPU-h. Write results/probes/p50.md (Korean, paired SE) + report.md p50 section; jobs lines (launch with eta, end "status":"done").
Contrast: kind allocation-rule comparison at equal state bytes. All arms: same Eq. 8 cost (calib118 / E-0118 calib, WikiText-2 train 32 x 2048), same GGA+PW codec (PW queue m=8), K3 KV (KIVI g128), W4 model, MATH p12 dev items, seeds 6-9, one 480-row job per arm (p12acc pipeline, as P39DG6 / P46G82). State bytes within 0.2 % across arms at each budget.
Arms (each differs from the next in ONE thing, state it per comparison as "differs: ...; same: ..."):
- G = GGA+PW paper rule (E-0136 mkplans136.py: stage-1 DP over 768 heads, P=32 fp16 pivots by risk, stage-2 DP, menu {2,4,6,8}); only within the paper range (<= 15.1 MB).
- D = per-head exact DP on the same cost, menu {2,4,6,8,16,32}, no forced pivots (E-0118 / p12 D plans).
- DG = D with costs pooled to the 96 groups (24 layers x 8 heads), one width per group (p27 DG plans).
Already measured (82 MB = 9.09 MB state, seeds 0-3/6-9): DG82 - G82 +6.5±1.3 (8 seeds), D82 - G82 +3.5±1.7, DG82 - D82 +4.6±1.8; 93 MB (~20 MB state) DG93 - G93 +0.2±1.7. State-only bf16 KV (E-0136): D - G +16.2±2.9 (7 MB), +4.2±2.3 (9.09), +2.2±1.8 (12). Reuse P39DG6, P46G82 for 9.09 MB.
Known pitfall: p12/p12acc.sh exits 1 after a SUCCESSFUL job; launch ONE tag per docker exec -d. Do not edit p12acc.sh.
Plan: one call.
Do:
1. Plans G / D / DG at state budgets 6, 7, 12, 15 MB (+ 9.09 reused; G at 6/7 MB: P reduced as E-0136 p2 did, say so). Check bytes, width histograms, pivot counts.
2. Smoke one item per new plan, then accuracy jobs (12 new arms). Cap-hit, measured mean peak MB.
3. Table: accuracy by budget for G, D, DG; paired DG-G, D-G, DG-D per budget; pooled curve; where (budget) the DP gain vanishes.
