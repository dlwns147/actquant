# E-0132 p3 — K3-LS20 replicate on FRESH items (is the late switch a real win before a method-contest prereg?)
Read experiments/E-0132/prereg.md, report.md "probe p2" (results/p2/ana_ls.md), experiments/E-0128/report.md "probe p3h" and "probe p4", experiments/E-0110 (late-switch definition/code).
1. Fresh item set: 120 MATH items (long-output, same difficulty filter as the dev 120) that are DISJOINT from the dev 120 and from every item used in E-0121/E-0128/E-0132; write the id list + selection rule + seed to results/p3/items.json before any run.
2. Same fast path as p2 (acc128c / run125 path, cap 16,384 tokens, 2 seeds per item). Arms per cap:
   - 96 MB: K3-LS20, K3-LS30 (late switch fp32 -> S30), K3-S20, K3-S30, K3-fp32.
   - 128 MB: K3-LS20, K3-S20, K3-S30, K3-fp32.
   gs15 GPUs 0, 1, 2, 4, 5 only (fresh-free check before each launch; never 3, 6, 7); smoke one item first; one arm per GPU, queue the rest.
3. Paired tables per cap (fresh set alone, and pooled with the p2 dev rows where the arm exists): LS − each static cell, pt ± paired SE over items. Decision line: if K3-LS20 (or LS30 at 96) beats the best static cell by >= 2 SE pooled at both caps -> write "GO prereg method contest"; else "NO GO" with the numbers.
4. Korean section "probe p3" in E-0132 report.md. Budget <= 12 GPU-h. Work through all steps; no questions; wait for your own runs in this call.
