# E-0162: which verdict items are still fresh, and what contest size they allow

status: p1 done (0 GPU-h, no verdict; no model run)

## p1 (2026-12-19): the counts reconcile; a precise two-task contest fits in 64 GPU-h on defensible items
Plan step 1219-1144-G_80 S1. CPU only, 0 GPU-h. Full text `results/probes/p1.md`; data and lists `results/data/`; code `code/`.
- **2,178 / 2,148 / 1,078:** 2,178 = MATH strata items. 2,148 = audit used-set over all universes = 1,100 strata + 316 pool-not-strata + 238 outside the pool + 494 ZebraLogic (audit159 re-run, all ids reproduced). Strata used = 1,100, so unused = 1,078 = the items with only the E-0118 A0 length-screen row.
- **MATH classes (2,178):** chose-on 654, E-0132 p26 plan cells 210 (ambiguous), scored in a verdict only 210, E-0133 length ledger only 26, length screen only 1,078. Sets: A = 1,104, B = 1,314, B+ = 1,524 (bins 2–4K / 4–8K / 8–12K / 12–16K: A 140/690/219/55, B 192/746/274/102).
- **ZebraLogic (1,000):** no item chose a plan (by file and report evidence). 506 untouched (all grids with a side ≤ 2, 3×3, 3×4, 4×2, 4×3, plus 26 of 3×5/3×6/5×3/6×3), 40 length-screen only, 454 scored; 320 of the 360 4–6-per-dimension puzzles were scored. A = 546, B = 1,000. Room above DB7 is known only on 3×5, 3×6, 5×3, 6×3 (E-0156: fp32 90.0 %, DB7 22.9 %, GGA+PW 85.2 %); 4–6 grids hit the cap in 50–95 % of fp32 K3 rows.
- **Seven arms, 5 comparisons:** MATH 960 × 3 (26.8 GPU-h; power 0.90 a−b +4, 0.80 c−HX1017 +3 on the mixed proxies) or 1,020 × 5 (47.5; 0.98 / 0.81 under the high proxy for both) on set A; ZebraLogic 120 × 8 (13.2; minimum detectable 5.9 parent, 7.1 a−b points) + RULER-hard 0.96: totals 40.9 and 61.6 GPU-h, inside 64. 480 × 8 gives only 0.53 for c−HX1017 under the high proxy.
- **Four arms (a, b, DB7, rule):** MATH 930 × 2 (9.9 GPU-h, power 0.81) up to 1,080 × 4 (23.0, 0.98); ZebraLogic 120 × 8 = 7.5; all fit under both proxies.
- **Open / flagged:** 210 items (9.6 %) of E-0132 p26 are the one group the files do not settle; below the 10 % stop. Variances are proxies, unit costs are linear scalings from other mixes, Zebra variance and cost come from 15–18 cell puzzles. 2,801 pool items were never screened (about 2.5 GPU-h to add roughly 1,450 strata items, extrapolated).
- By the plan: an affordable design with defensible items exists, so qualification goes on. Not committed.
