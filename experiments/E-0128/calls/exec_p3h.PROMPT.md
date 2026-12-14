# E-0128 p3h — collect p3e, check completeness, rerun failures, PoC decision (D-104/D-106)
Read experiments/E-0128/report.md "## probe p3b" and "## probe p3e". The p3e workers (acc128c.sh, gs15 GPU 0/1/5) have exited: 48/48 queue entries claimed, /SSD/actquant_rloop/E-0128/p3e/acc holds 72 files.
1. For every queued run and every p3b DP-pick run: check it finished with 120 scored rows (item x seed); list failed / partial runs with their log tail.
2. Rerun failed / partial ones on gs15 GPU 0, 1, 5 (fresh-free check each; never 2,3,4,6,7), one arm per GPU, wait for them in this call (they take ~12 min each); no new arms.
3. Run code/ana128e.py (complete 120x3 cells only as best static) -> per cap 96(@8K)/128/160/192: DP pick vs K3-fp32, K3-S20, K3-S30, PK on the same fast path, paired (item, seed), item-clustered SE; best static per cap.
4. PoC decision line (prereg): the one-search DP pick is within 1 SE of, or better than, the best static cell at every cap -> PoC success; else name the caps where it loses and by how much. Exploratory, no verdict. Korean section "probe p3h"; `finding:` line. Work through all steps; no questions.
