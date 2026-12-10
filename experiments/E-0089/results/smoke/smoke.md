# E-0089 smoke (exec_1, 2026-12-10)

Code hash (find code -type f | sort | xargs sha256sum | sha256sum, inside E-0089): 2ef749d79e4f955823e97ce09ff0975799d1a989661cdc50fca405c2659ded12

## Sanity test
- Engine = E-0085 engine85.py, byte-identical copy (its sanity vs stored E-0062 generations: E-0085/results/smoke).
- Memory formula: run89 reports memory_bytes per arm; expected (enum89 / budgets89) vs actual, tolerance 0 bytes:
  w4kv2 6547314688 = 6547314688; w4kv4 6846797824 = 6846797824; w4kv3 6697056256 = 6697056256; knap_lo 5535126336 = 5535126336 (E-0085 timing); grid_lo 5533326336 = 5533326336.
- Arms really differ: on smoke|687 the token counts are fp16 4029, w4kv2 1849, knap_lo 2375, grid_lo 1951 (same per-item sampler stream).

## Production scorer on 3 MATH-train items per arm (runs E-0089-smoke-*, rc 0 except smoke-w4kv3 killed by me on GPU 7, rc 143, re-run as smoke-w4kv3b)
finalize89.py -> results/smoke/{per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, examples.md}; log: results/smoke/finalize_smoke.log
- fp16, w4kv2, w4kv4, w4kv3: 3/3 correct. knap_lo, grid_lo: 2/3 (smoke|7335 no_boxed: closing brace missing). u_mid (pre-lock draft, not an arm): 2/3 (cap).
`python scripts/score.py experiments/E-0089 --results results/smoke` (results/smoke/score_smoke.json): verdict none, lock_ok true, problems:
["no ```predictions block with rows in prereg.md"] (measurement prereg: no win / kill rows exist, so no row can show a value).

## Known-answer contrast (code/known_answer89.py, code/known_answer.py)
Arm a = [0,1,0,0], arm b = [1,1,0,1] per unit: registered paired difference a - b = mean(-1, 0, 0, -1) = -0.5, wins 0, losses 2, exact
two-sided sign test p = 2 * (1/4) = 0.5. Computed: diff -0.5, wins 0, losses 2, sign p 0.5 (match, tolerance exact). sign_p(0, 10) = 2/1024 asserted.
mathscore failure types: [think, </think>, boxed 1/2, im_end] correct; boxed 3 wrong_answer; no </think> at cap cap_open_think; stop without </think> stop_open_think: 4/4.
