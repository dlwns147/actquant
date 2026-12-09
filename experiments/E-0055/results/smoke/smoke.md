# E-0055 smoke

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0055, after the last edit):
`ed0d34a2167711d2aa12b7f7a1b9762411aeac24640cb7ab292b6df6d01257c8` (final). The CPU smoke steps below ran on hash
`b59c1fdd...`, which differs only by a code/__pycache__/verdict.pyc file (deleted) and one line added to finalize.sh
(`export PYTHONDONTWRITEBYTECODE=1`, so the cache is not re-created). The full jobs' jobs.jsonl code_rev b59c1fdd114c is that same code.
The GPU smoke jobs (E-0055-smoke-{fp16,knapsack,s0le}, jobs.jsonl code_rev 9bbe8714b17a) ran code/score_items.py
(sha256 c0a17d2e...) which is unchanged since; the later edits are CPU-only files (verdict.py, test_fixtures.py,
smoke_check.py, make_outputs.py, job.sh WAIT_PID option, launch.sh, finalize.sh), and every CPU step below was re-run on
the final code.

Smoke units: per arm, the first 5 unique questions of each task + E-0053's 12 smoke questions = 32 per arm (8 per task),
real + content-free prompt, full label set (str(0..n-1)), greedy generation. rc 0 for all three; peak 32.5 GiB;
fp16 / knapsack shared GPU 7 (935 / 940 s), s0le alone on GPU 4 (556 s).

## Sanity test (prereg)
| check | expected | actual | tol | ok |
|---|---|---|---|---|
| (a) constrained raw argmax = E-0053 smoke predictions, fp16 | 12/12 | 12/12 (scores bit-identical, max diff 0) | exact | PASS |
| (a) same, knapsack (finals:13) | 12/12 | 12/12 (max diff 0) | exact | PASS |
| (a) same, s0le:6 | 12/12 | 12/12 (max diff 0) | exact | PASS |
| (b) +50 on label "0" of fp16 trec_coarse i=0, real AND content-free: per-item calibrated prediction | unchanged ("2"), max abs diff of calibrated log-probs 0 | "2" -> "2", 8.9e-16 | 1e-9 | PASS |
| (b) same: raw prediction moves | "2" -> "0" | "2" -> "0" | exact | PASS |

The E-0053 label set (labels found in the context) equals the full label set on all 36 items (and on all 96 smoke rows,
field ctx_labels_full).

## Known-answer contrast (registered difference: gap, f_S, d_S; code/smoke_check.py on the smoke scores)
knapsack := FP16, s0le := FP16 + 30 on semantic class 0 (through each item's permutation) in real AND content-free
scores. The prereg's formula predicts: gap_raw = the number of questions the shift flips (direct count 15), and since
the allocation-induced content-free offset of s0le is exactly the planted shift, f_S = 1 and d_S = 1 (corrected s0le
margins equal FP16's). Actual: gap_raw 15, f_S 1.000, d_S 1.000 (f_L 0.000, f_J 1.000). PASS.
Contrast: the same shift in the REAL scores only (prompt-specific; content-free unchanged): expected gap_raw 15, f_S 0;
actual 15, 0.000. PASS.

## Fixtures (code/test_fixtures.py, B = 10,000; results/fixtures.txt): 12/12 PASS
LOO joint fit = least squares (max diff 2.8e-12); semantic shift -> WIN (S, J); literal '0' shift -> WIN (L, J), f_S 0;
joint-only -> WIN via J only, f_S = f_L = 0; straddling -> HOLD (f_S 0.333 [0.193, 0.483]); raw net 19 -> HOLD
(precondition); review_5 overshoot -> d = 0, HOLD; review_4 wrong arm -> d = 0, HOLD; review_4 partial semantic ->
HOLD (f_S 0.34 [0.23, 0.45], f_J 0.00), not KILL; review_3 new discordance -> f 1.0, d 0, HOLD; review_2 common bias ->
f 0 (KILL; reported full-offset f 1.0); noisy refit -> f_S interval [-2.15, 0.86], HOLD.

## Production scorer on the smoke (verdict.py B 10,000 -> make_outputs.py -> score.py)
verdict.py on 32 questions: HOLD (precondition: raw pooled net gap 9 < 20); f_S 0.00, f_L 0.22, f_J 0.22 (smoke only,
not a result). per_unit.jsonl 992 lines (32 questions x 3 arms x 9-6 conditions + production + flags), by = task,
class, q_in_demos, arm, calib.

`python scripts/score.py experiments/E-0055 --results results/smoke` (results/smoke/score_smoke.json):
- win verdict_win_flag all vs none: value 0.0, not met; kill verdict_kill_flag all vs none: value 0.0, not met
- problems: [] ; lock_ok true; notes: the flag groups have the same value on every unit (by design: the verdict of
  record is results/registered_verdict.json; the flag is repeated per question, and a zero "none" group carries the
  rows' `vs: none`, see report Deviations).

## exec_2 (2026-12-09): exact f / d fix (launch_1)
- code/verdict.py: f, d = (gap_raw - remaining) / gap_raw from exact integer counts (frac_removed); 6/20 == 0.3 exactly.
- Known-answer boundary: gap_raw 20, 14 remaining -> f = d = 0.3 exactly (old: 0.30000000000000004); with lower = 0.3
  the verdict is HOLD, not WIN (fixture 'lower bound exactly 6/20 -> not WIN', PASS). Fixtures 13/13 PASS at B 10,000.
- verdict.py re-run on results/smoke: HOLD (precondition: raw gap 9 < 20); upper.d.S = 0.3 (was 0.30000000000000004).
- `python scripts/score.py experiments/E-0055 --results results/smoke`: problems [], every row value 0.0 (unchanged).
- Code hash: 6d2423f7b8e252e58557c5b44d47bee2905e24075f863d214f0b7eba6a27d135
