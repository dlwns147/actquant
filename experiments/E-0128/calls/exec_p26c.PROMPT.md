# E-0128 p26c — redo Part A on fresh items (PI stopped the first Part A)
GPUs: gs15 1, 2, 4, 5, 7 (check < 100 MiB right before launch; never 3, 6; GPU 0 runs Part B — leave it). Executor: sonnet. Continue results/probes/p26.md and the report.md p26 section. Budget <= 20 GPU-h. Brief exec_p26.PROMPT.md still applies except the items.
What happened: Part A used `E-0132/items/e137_math240.json` = E-0137's frozen HELD-OUT confirmation manifest (exec_1 of E-0137 draws it). Using it as dev burns E-0137's test items. The PI killed the p26acc.sh workers (GPUs 1,2,4,5,7) at ~07:3x. From now on e137_math240's 240 ids count as DEV ids (E-0137 will redraw with them excluded; do not touch E-0137 files).
Do:
1. Move gs15 E-0132/acc26 (partial outputs) and the REF4 outputs to E-0128/p26/burned_e137/ and say so in p26.md; never use them.
2. New items: from the E-0118 pool (experiments/E-0118/results/gs15/items/strata118.json) exclude every id in gs15 /SSD/actquant_rloop/E-0132/items/*.json (this includes e137_math240), pilot118, smoke20, fresh120, fresh120_p12, all other dev ids; draw 240 (60 per E-0118 A0 bin 2-4K/4-8K/8-12K/12-16K, sorted ids, random.Random(126) without replacement); freeze as E-0132/items/p26_math240.json with sha256 in p26.md. Check 0 overlap with e137_math240 and all dev ids.
3. Rerun REF4 (KIVI K4 + fp32 state, seed 0) on p26_math240 for the length bins, then Part A steps 1-3 of exec_p26 unchanged (same 11 plans, 2 seeds).
4. jobs lines for every launch (eta) and end ("status":"done").
