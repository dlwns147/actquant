# E-0044 smoke

## Sanity test (prereg Sanity line)
| check | expected | actual | tolerance |
|---|---|---|---|
| FP16 model (no compression), 20 fresh prompts (alloc 0 items 0-19): divergence events | 0 | 0 (20/20 `correct`) | exact |
| r0 replay reproduces the generated token at the divergent step | >= 99% of events | 1/1 (smoke, 1 event) | >= 0.99; full-panel value pending |
Source: `results/heads/fp16_sanity_summary.json`, `results/smoke/metrics.json` (r0_reproduces_rate).

## Pipeline smoke (E-0044-smoke, slurm 1749629, node n85, code rev a49b2ec9…, with common.py's splice rule replaced
mid-job before the gen stage, see report)
- gen alloc 0 (band_5.155_01), item 0: divergence, eligible, 5.1 s/prompt; prompt 16,2xx tokens.
- select: 1 eligible event, hash_overlap 0, key_overlap 0 (1,202 old hashes checked).
- panel: 1 event, phase A 14 s, total 21.4 s; r0 reproduces the generated token; r0 not recovered, r1/r2/r3 recovered.
- aggregate: per_unit.jsonl + metrics.json written.

## score.py (`python scripts/score.py experiments/E-0044 --results results/smoke`), full output in score_out.txt
| role | metric | dir | thr | value | status |
|---|---|---|---|---|---|
| win | eligible_events | above | 299 | 1 | not met |
| win | disagreement_d_lower95 | above | 0.15 | 1.0 | met |
| win | disagreement_d_upper95 | below | 0.27 | 1.0 | not met |
| win | union_recovery_upper95 | above | 0.5 | 1.0 | met |
| kill | eligible_events | below | 100 | 1 | met |
| kill | disagreement_d_upper95 | below | 0.15 | 1.0 | not met |
| kill | union_recovery_upper95 | below | 0.5 | 1.0 | not met |

verdict `invalid`, problems: **"win and kill rows on disagreement_d_upper95 of all overlap"** (lock_ok true).
Every row shows a value, but the problem is structural in the locked prereg (win `upper95 < 0.27` and kill
`upper95 < 0.15` intersect), so the smoke gate cannot pass on any data. → status infeasible.

## Later smokes
- E-0044-smoke2 (slurm 1749684, n85, rev 2825b215…): parser fixtures PASS (PARSER_OK, incl. near_miss / splice /
  wrong_record / malformed / echoed key); then `CUDA error: uncorrectable ECC error` on n85 at model build (hardware). EXIT 1.
- E-0044-smoke3 (slurm 1749697, --exclude=n85, rev 64ef6ec7…, current code incl. the headroom metric): PENDING
  (Priority) at the end of this call; it writes into results/smoke/ (overwrites the files above) when it runs.

## Code hash (find code -type f | sort | xargs sha256sum | sha256sum, in experiments/E-0044)
current: 64ef6ec70da092ff92b9da438b7b3b59fd849609e14c66bdbadfc1eae9ec8787

## exec_2 check (2026-12-07 18:31), prereg revision 5
- prereg.md sha256 1b4e7a93… = prereg.lock. Code hash 64ef6ec70da092ff92b9da438b7b3b59fd849609e14c66bdbadfc1eae9ec8787 (unchanged).
- score.py on the existing results/smoke (smoke 1 outputs, older aggregate.py): verdict `hold`, `problems: []`;
  row `disagreement_d_upper95_headroom` = no data (metric not in the old per_unit.jsonl). Output:
  score_out_rev5_oldoutputs.txt. Gate NOT passed yet.
- E-0044-smoke3 (slurm 1749697) still PENDING (Priority); it will run the current code and overwrite these files.
