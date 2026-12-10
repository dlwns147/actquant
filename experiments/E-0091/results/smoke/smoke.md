# E-0091 smoke (revision 5; exec_2, 2026-12-10)

Code hash (final, `find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0091):
`57d220f2d3497b880580ee030baf17d0a1b08165b4807dc39a04ffc574a1271e`

## Sanity test (CPU; code/sanity5.py -> sanity5.json)
The official LongProc scorers were run on known answers for every cell item and smoke item of both models: 1910 / 1910 pass. Tolerance is
exact (1e-9).
- **html_to_tsv**
  - reference: expected F1 1, actual 1
  - first half of the rows: expected recall = h/n plus exact duplicate rows of the second half, actual equal to that and consistent
    with the halves read (official normalisation can merge more duplicates; 2 pages show this)
  - empty output: expected 0, actual 0
- **countdown**
  - reference: expected accuracy 1 and partial 1, actual 1 / 1
  - reference cut at 50%: expected accuracy 0 with partial in (0, 1), actual matches
  - wrong solution: expected 0, actual 0
  - unsafe solution text: expected 0 with `guarded` set (eval not called), actual matches

## Known-answer contrast (code/known5.py -> known5.json; synthetic rows on real dense items through finalize5)
- **Cell B, 10 main items.** FP gets all 10 right. The arm gets 4 right and 6 wrong, and 3 of the 6 hit the cap.
  - registered gap = FP - arm: expected +0.600, actual +0.600
  - finish gap: expected +0.300, actual +0.300
  - n: expected 10, actual 10
- **Cell A, 6 main items.** Both arms give the reference. Gap: expected 0.000, actual 0.000.
- **Pilot rows (arm wrong) are excluded from the gap.** Verified: the gap above is unchanged.

## GPU smoke (r5_smoke items, never in a cell; decode cap 768 for the smoke only)
- **Items.** 2 html_2k items with prompts of 15.6-15.9K tokens, and 2 countdown_0.5k items. 32 rows: 5 dense arms + 3 hybrid arms
  x 4 items.
- **Runs.**
  - Hybrid: `E-0091-r5-smoke-h-g5` (GPU 5, rc 0).
  - Dense, first try: `E-0091-r5-smoke-g5` (GPU 5, rc 0). It was **discarded**: 6 of the 8 quantized-arm cell-B rows had all-NaN
    log-probs (767 / 768 steps). engine85 allocates K / V with `torch.empty`, and the second allocation after `free()` (cell A ->
    cell B) reads garbage in the masked tail. E-0093 found the same.
  - The fix is in code/run5d.py: zero K / V after every `alloc`; engine85 itself is unchanged.
  - Dense re-smoke: `E-0091-r5-smoke2-g6` (GPU 6, alone, rc 0). **0 NaN rows in all 32 rows.** finalize5 now flags any NaN row as
    type `nan_logits`.
- **Production scorer.** finalize5 -> per_unit.jsonl (96 lines: score / finish / tokens x 32), outputs.jsonl, metrics.json, r5/tables.md.
- **Raw rows.** /SSD/actquant_rloop/E-0091/raw5_smoke2/dense and raw5_smoke/hybrid, combined through raw5_smoke_comb (symlinks).
- **`python scripts/score.py experiments/E-0091 --results results/smoke`** (score_smoke.out):
  - lock_ok true
  - the only problem is "no predictions block in prereg.md". This prereg is a measurement with no win / kill rows, so it has no rows
    to check.
- **Every path the full run uses was exercised:**
  - html capped, with and without a loop
  - countdown correct with a trace, correct without one, wrong finished, and capped
  - batch 2 for both models
  - dense cell A -> free -> cell B in one process
  - hybrid kv4 / kv2 with PACE calibration
- **Timings.** Dense on GPU 6 alone: 57-82 s per arm, including a 13-29 s load. On GPU 5, shared with E-0093's 3 jobs, it was 4x
  slower.
