# E-0128 p3g — the GPU parts p3f could not run (gs15 GPU 4)
Read experiments/E-0128/report.md "## probe p3f" (its list of steps that need a GPU) and prereg p3c/p3d bullets. D-108: no decode replay (fast128 token-level / prefill passes only).
1. GPU 4 only (fresh-free check; never others). <= 1.5 GPU-h.
2. The 2K pass for sigma, mu, F_h, rho_l -> the full closed-form costs; test whether they predict the 34 measured front points better than the additive sum (p3b: rho 0.998, measured up to 1.7x above at the cheap end).
3. Pair measurements for cross terms (KV x state, head x head): a small designed set (e.g. 24 pairs among the highest-cost units) with fast128; interaction = pair − sum of singles; is any cross term large enough to change a DP pick at 96/128/160/192 MB?
4. If (2) or (3) changes a pick, write it to results/p3f_picks.json for the p3e accuracy queue. Korean section "probe p3g". Work through all steps; no questions.
