# E-0128 p3e — finish the DP PoC accuracy contest on ONE path (D-104/D-106)
Read experiments/E-0128/prereg.md and report.md "## probe p3b" first.
1. Let the running p3b accuracy queue (acc128.sh, gs15 GPU 0/5, 4 DP picks x 3 seeds, eta ~06:30) finish; do not relaunch what is running. Collect the 3-seed table.
2. Same path: the comparison cells must run on the same E-0125 fast path as the DP picks (E-0125 p1 showed -1.9 pt between the paths). Run K3-fp32, K3-S20, K3-S30, PK (fp32) on the fast path at each pick's cap (96 MB @8K lookup, 128, 160, 192), dev 120 items, 3 seeds, cap 16,384 — and the cap-192 cells nothing has yet. Cheapest-first; reuse any fast-path row that already exists (E-0125 p1 rows).
3. GPUs: gs15 0, 1, 5 (fresh-free check right before each launch; GPU 1 frees when the p3b unit worker idle-exits); never 2, 3, 4, 6, 7. One arm per GPU. Budget: the 20 GPU-h left of p3b's 24.
4. Table per cap: DP pick vs each comparison cell, paired by (item, seed), item-clustered SE; best static per cap; the K3-S30 160 MB 98.0% oddity in the E-0121 table checked (pairing bug?) and explained.
5. Korean section "probe p3e" with the decision line: does the one-search DP pick match or beat the best static cell at every cap (PoC success = within 1 SE or better at all caps)? Exploratory, no verdict.
