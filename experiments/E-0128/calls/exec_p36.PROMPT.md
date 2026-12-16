# E-0128 p36 — First test (scouts/261216-1044-ABl1 K1, step 0): headroom of any state price at 72 / 82 MB
GPUs: prepare now, launch on lanes free at launch time: gs15 GPUs < 100 MiB not in a running p32-p35 jobs line (never 3, 5, 6), or Slurm shared A100-80GB/H200 (QOS add_hpgpu, exclude n65,n84,n49,n80,n60; 4 CPUs/GPU; no --time) after a one-item smoke. Executor: sonnet. Budget <= 4 GPU-h. Write results/probes/p36.md (Korean, paired SE) + report.md p36 section; jobs lines.
Contrast: kind attribution. Varied: state precision (plan's quantized state vs unquantized fp32 state). Held fixed with basis: the KV plan of each anchor (JG72's KV plan; K3 for DG82), W4 AWQ weights, same harness and items/seeds as p27. Shared unit: item x seed.
Already measured: p27 (DG82 79.3, JG72 74.9, 6 seeds, p12 items); E-0121 p1d / E-0128 p3h report K3 + unquantized state 78.6-81.4 on the same items (at an 8K cap; check the cap).
Plan: one call. Ceiling − anchor < 4 pt at both budgets -> K1 retired (no state price can win by the gate margin); >= 4 at 72 MB -> K1 map construction is briefed next for 72 MB only.
Do:
1. From records: the exact K3 + fp32-state accuracy on p12 items at the 16,384 cap, if it exists; say which.
2. Run the missing ceilings at 16,384 cap, 120 items x 4 seeds: C72 = JG72's KV plan + fp32 state; C82 = K3 + fp32 state (only if step 1 has no 16K-cap row). Report measured peak memory of each.
3. Paired diffs C72 − JG72, C82 − DG82 (seed-mean per item, SE over items), cap-hit rates.
