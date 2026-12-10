# E-0091 smoke (revision 6: engine93 dense, exec_3, 2026-12-10)
Code hash (find code -type f | sort | xargs sha256sum | sha256sum, in experiments/E-0091): `05e0bad7ece3e74b64b9e37c959aa9671ffcad93576ea4f36afc9046e63f0b9e`
(the r5 smoke is kept, discarded, in results/smoke/r5_discarded/ and results/smoke/r5/.)

## Sanity (CPU; code/sanity5.py -> sanity5.json)
Official LongProc scorers on known answers over every cell and smoke item: expected 1910 / 1910 pass, actual 1910 / 1910, tolerance exact (1e-9).

## Known-answer contrast (code/known5.py -> known5.json; synthetic rows through finalize5)
Cell B, 10 main items: FP right on 10; arm right on 4, wrong on 6 (3 capped). Registered gap FP - arm: expected +0.600, actual +0.600; finish gap expected +0.300, actual +0.300; n expected 10, actual 10. Cell A: both arms the reference: expected 0.000, actual 0.000. Pilot rows excluded. ALL OK.

## GPU smoke on engine93 (runs E-0091-r6-smoke-g2 = fp16, E-0091-r6-smoke-g4 = w4kv4 then w4kv2; both rc 0)
- Items: r5_smoke (2 html_2k items of 15.6-15.9K tokens, 2 countdown_0.5k items; never in a cell), decode cap 768 (smoke only), batch 2, fp16 -> engine93 mode 'fp', w4kv4 / w4kv2 -> mode 'packed' (packed KIVI + Hadamard K and V, project AWQ W4).
- 12 rows (3 arms x 4 items). Non-finite values in margins / lps / ents: expected 0, actual 0 (all 12 rows). No NaN row.
- Production scorer: code/finalize5.py --raw raw6_smoke --items r5_smoke -> results/smoke/{per_unit.jsonl (36 lines), outputs.jsonl, metrics.json, tables.md}.
- `python scripts/score.py experiments/E-0091 --results results/smoke` (score_smoke.out): lock_ok true; the only problem is "no predictions block in prereg.md" (a measurement without win / kill rows; same as r5).
- Paths exercised: html capped (768) in all arms, countdown finished with stop token (fp16 2/2, w4kv4 1/2, w4kv2 1/2) and capped (768), dense cell A -> free -> cell B in one process (no NaN: engine93 allocates zeroed buffers).
- Speed at B = 2: 62 s for cell A (2 items, 16.4K prompts + 768 tokens), ~12 steps/s.
- Mixed-bit arms (knap / grid, engine93x) were NOT smoked here: the guard (code/guard_s6.py) blocks them until E-0093 writes results/s6/PASS.

## Fix round 7 smoke (engine93s), 2026-12-10
- Job E-0091-r7-smoke-g5 (GPU 5, rc 0), 4 items per arm (2 html_2k + 2 countdown_0.5k, cap 768), raw in /SSD/actquant_rloop/E-0091/raw7_smoke/dense/{fp16,w4kv4,w4kv2}.jsonl.
- fp16 (engine93 'fp', unchanged): identical generated lengths and text starts to the rev 6 smoke on engine93 (768 / 768 / 436 / 537 tokens).
- w4kv4 / w4kv2 (engine93s): all 4 items finish with sane text; lengths vs engine93: w4kv4 768 / 768 / 420 / 768 (engine93: 768 / 768 / 428 / 768), w4kv2 768 / 768 / 428 / 768 (engine93: same). Differences are the expected bf16-noise-level drift (E-0093 step 9). No NaN, no empty output.
- Code hash after the fix (run inside E-0091): f2639586433ca9a2
