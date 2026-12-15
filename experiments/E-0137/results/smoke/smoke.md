# E-0137 smoke (call exec_1, 12-16 ~01:35; code hash 6e2513d533f1d26d704ab5251242bb688400866f1401b3a9b064dff275c28d27)
Smoke: 2 items (e137_smoke2: first and last of the frozen draw: precalculus|631 [2-4K], algebra|1013 [12-16K]) x seed 0 x {D93, G93}, cap 1024, GPU 0 (D) / GPU 1 (G), RTX PRO 6000, via code/smoke.sh -> code/e137acc.sh. Ran twice (first run, then again after the worker's exit-code fix; the second run is on the hashed code): both EXIT 0, 15 s generation each, 2/2 rows scored.
Rows: results/smoke/{D93sm,G93sm}_pm.jsonl, pu_*.jsonl (all 4 rows hit the 1024 cap, value 0, n_in 102/89 identical across arms), per_unit.jsonl, verdict_record.json.

## Sanity / known-answer (E-0128 p12 rows through analyze137.py)
Expected: mean D−G = +4.6 pt (D93+D93r vs G93+G93r, fresh120_p12, 4 seeds, 120 items). Actual +4.583 pt (D 78.75 %, G 74.17 %), tolerance ±0.1: PASS. Also from it: one-sided 95% bounds [+1.88, +7.50], peak D 91.28 / G 94.88 MB, cap hits 82 vs 108, mean n_gen 8486 vs 9026 (results/smoke/verdict_ka.json; verdict would be accept). Peak function = ana_p12's (sched121 cummax); reproduces p1's D93 ledger→measured ~92 MB (91.3 on this item set).

## Decision cases (synthetic rows on the 240 frozen items x 4 seeds, through analyze137.py; results/smoke/decision_cases.json)
a D>G clear: accept (expected accept) ✓ · b D<G clear: defeat ✓ · c equal: unconfirmed ✓ · d D peak 100.4 MB (>96): not_qualified ✓ (G raised equally so only the D clause fails) · e G peak 82.4 vs D 88.4 (<D−3): not_qualified ✓ · f a seed missing for 10 items of one arm: incomplete ✓ · g small gap (+1.35, lower bound −2.08): unconfirmed ✓ · h known +20 pt contrast: +19.9, accept ✓. All 8 pass.

## Reference match
Not run as a separate unmodified-reference run: both arms use the identical worker, engine (run131.py / v125-fq), plans and scorer as the E-0128 p12 runs, which are the accepted path; the known-answer test above reproduces the p12 numbers through the new analyzer. The smoke input token ids match between arms (n_in 102/89). Backend: TRITON_ATTN (run131 default). Model /SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16.
## Production scorer
scripts/score.py: verdict none, "no predictions block with rows in prereg.md" (prereg has none; nothing to fix without editing the prereg). Decision comes from analyze137.py. Smoke verdict_record on 2 all-zero items: diff 0, verdict "defeat" (hi ≤ 0 on a degenerate 2-item bootstrap; not informative).
Known gaps: results/smoke/outputs.jsonl came from the first smoke run (same rows). Peak at cap 1024 is ~41.5 MB (short generations), not representative.
