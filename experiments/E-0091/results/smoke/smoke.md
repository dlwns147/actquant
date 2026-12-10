# E-0091 smoke (exec_1)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0091), after the last change:
`bcdd2a2003048b7a295d1755f40d0005e9971f3798b141512be704a66e8168b6`. The GPU smoke ran on code_rev 101d2fe7c6afb437 (jobs.jsonl);
changed since: hybrid91.py (html_to_tsv batch 1 after the OOM below; NOT re-smoked), finalize91.py (failure-type rule, score_raw;
re-run on the smoke raw rows), launch.sh / finalize.sh / known_answer.py (new).

## Sanity test (official scorers on known answers) — `sanity.json`
48 / 48 cases within tolerance 1e-9: vt / mk3 gold -> 1, wrong -> 0, gold but capped -> 0; BABILong qa1-3 gold sentence -> 1,
other label -> 0; html_to_tsv reference -> F1 1 and second-half recall 1; only the first half of the gold rows -> recall h/n,
first half 1, second half 0; empty -> 0.

## Known-answer contrast through finalize91 — `known_answer.json`
Synthetic rows on the dense smoke items: FP right everywhere; arm right on vt / mk3 and html_0.5k, wrong on qa1-3.
Expected by the prereg's formula gap = FP - arm: short tier per L = (5 - 2) / 5 = +0.600 (16K and 32K), medium 0.000,
change short -> medium = 0 - 0.6 = -0.600. Actual: +0.600, +0.600, 0.000, -0.600. ALL OK.

## GPU smoke (2 items per task, 1 per input length for RULER / BABILong, 2 html items per tier at the 16-32K bin)
Co-located with E-0090 on GPUs 0 (dense fp16 -> w4kv4 -> w4kv2), 7 (dense knap5.155 -> grid5.155), 3 (hybrid fp -> kv4 -> kv2),
memory caps 36 / 36 / 20 GiB. **Stopped after ~4.5 min by the brief's rule**: E-0090's time per 2000 decode steps, last
interval before vs during: GPU 0 217 s -> > 369 s (no line yet when stopped), GPU 3 204 -> 370 s (+81%), GPU 7 241 -> 334 s
(+39%); E-0090's own drift before the start was 157 -> 217 (g0), 167 -> 204 (g3), 261 -> 241 (g7). Jobs ended by exact PID,
"stopped" end lines in jobs.jsonl.
Done before the stop: dense fp16 and knap5.155: all short items + html_0.5k (not html_2k); hybrid fp: short + html_0.5k, html_2k
OOM at the 20 GiB cap (bs 2, 21-27K prompts; fixed: batch 1 for html); hybrid kv4: short items. Not smoked: dense w4kv4, w4kv2,
grid5.155 (same engine85 path as E-0085, where they ran), hybrid kv2 (same Sess61 path as kv4 with b = 2), every html_2k cell.
46 rows -> per_unit.jsonl / outputs.jsonl / metrics.json / tables.md (this folder).

## score.py on results/smoke — `score.out`
Runs; `problems`: "no ```predictions block with rows in prereg.md" (measurement prereg, no win / kill rows) and "prereg.lock
missing" (prereg not locked). No win / kill row exists to show a value.

## Read from the smoke outputs
- Cap rule bites the short tier: vt 32K, knap5.155 and hybrid fp answered all 5 names then kept explaining to the 60-token
  cap -> registered score 0, official string-match 1 (both recorded: score / score_raw).
- dense knap5.155 qa2 16K: "The milk is44444444444444444" (capped at 20, digit loop).
- html_0.5k W54_0.5k_2: fp16 and knap5.155 both capped at 1024 (15 gold rows, rows still being written), F1 0; hybrid fp
  wrote "N/A" columns (wrong_rows), F1 0. W308_0.5k_1: dense both perfect (486 tokens); hybrid fp dropped the header line,
  so the official parser used the first data row as header: recall 8/9, F1 0.941.
