status: done           # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0055

## Milestones
- [x] code written: code/score_items.py (GPU scoring job, extends E-0053 labelset_smoke.py), code/verdict.py (registered
  rule), code/test_fixtures.py (registered fixtures), code/smoke_check.py (sanity a/b + known-answer contrast),
  code/make_outputs.py (per_unit / metrics / outputs / breakdown), code/job.sh, code/launch.sh, code/finalize.sh;
  copied for reference: code/labelset_smoke.py, code/class_map.py (E-0053).
- [x] sanity test: (a) constrained raw argmax = E-0053 smoke predictions 36/36 (12/12 per arm; scores bit-identical);
  (b) +50 on one label in real and content-free scores: calibrated prediction unchanged (diff 8.9e-16), raw moves 2 -> 0. PASS.
- [x] fixtures: 12/12 PASS at B = 10,000 (results/fixtures.txt).
- [x] exec_2 fix (launch_1 issue): code/verdict.py computes f and d as (gap_raw - remaining) / gap_raw from exact integer
  counts (`frac_removed`), so 6/20 = float(0.3) fails the strict > 0.3 gates (old 1 - 14/20 = 0.30000000000000004 passed).
  New fixture 'lower bound exactly 6/20 -> not WIN' (drives the real pooled -> decide path): PASS. Fixtures 13/13 PASS at
  B = 10,000; the 11 other fixture lines are identical to exec_1. verdict.py re-run on results/smoke (B 10,000, seed 55):
  HOLD (precondition, gap 9), upper.d.S now 0.3 (was 0.30000000000000004), all other bounds equal up to float rounding;
  `score.py --results results/smoke`: problems [], all values 0.0 (unchanged). score_items.py not changed.
- [x] smoke through the production scorer: 32 questions per arm (5 first + E-0053's 3 per task), verdict.py -> per_unit.jsonl
  (992 lines) -> `scripts/score.py --results results/smoke`: both rows show a value (0.0, not met), problems [], lock_ok true.
  Known-answer contrast PASS (planted semantic shift: gap 15 = direct count, f_S = d_S = 1; real-only shift: f_S = 0).
  Details: results/smoke/smoke.md.
- [x] full run launched 2026-12-09 00:21 UTC: E-0055-full-fp16 (pid 60009), E-0055-full-knapsack (pid 60026), both on
  GPU 7 concurrently; E-0055-full-s0le (pid 60173, GPU 7) waits for the fp16 process to end, then runs. GPU 4 was in use
  at launch (45.9 GB), so launch.sh took its 1-GPU plan. host 163f1ef530de. Logs results/logs/E-0055-full-*.log; raw
  scores results/raw/shards/{fp16,knapsack,s0le}.jsonl (resumable: a relaunch of the same job.sh line skips done items).
- [x] done 2026-12-09 08:58 UTC: all three jobs (fp16, knapsack, s0le-r2) wrote EXIT 0 and end lines; finalize.sh ran (finalize.done 08:55), verdict.json written by score.py. Plan was: run `bash code/finalize.sh` (merges shards, checks 175/152/200/200 per arm,
  fixtures at B 10,000, verdict.py B 10,000 seed 55 (~10 min CPU), make_outputs.py, results/finalize.done, score.py ->
  verdict.json).

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`): `6d2423f7b8e252e58557c5b44d47bee2905e24075f863d214f0b7eba6a27d135`
(exec_2; before exec_2: `ed0d34a2167711d2aa12b7f7a1b9762411aeac24640cb7ab292b6df6d01257c8`)
(the jobs' code_rev b59c1fdd114c is the same code plus a stray code/__pycache__ file, deleted; finalize.sh got
`export PYTHONDONTWRITEBYTECODE=1` after the launch. code/score_items.py, the only file the GPU jobs run, sha256 c0a17d2e..., is
unchanged since the smoke).

Expected cost / time: E-0053 measured ~2.3 GPU-h per arm for the label scoring; generation adds ~2 s per item (~0.4 h per
arm). fp16 + knapsack share GPU 7 (each ~2x slower: smoke 935 s vs 556 s alone), then s0le alone: ETA ~08:00 UTC
2026-12-09; ~7.5 GPU-h + smoke 0.42 GPU-h, within the 10 GPU-h budget.

## Calls
- 2026-12-09 exec_1: wrote the code above, smoke (3 GPU jobs, CPU checks, score.py), launched the full scoring (3 jobs).
  Files changed (all inside experiments/E-0055): report.md, jobs.jsonl, code/* (10 files), results/fixtures.txt,
  results/smoke/* (raw/, smoke.md, smoke_check.txt, verdict.log, registered_verdict.json, item_table.jsonl,
  per_unit.jsonl, metrics.json, outputs.jsonl, breakdown.json, score_smoke.json), results/logs/E-0055-{smoke,full}-*.log.
  Nothing outside the experiment folder.
- 2026-12-09 exec_2: CPU fix from launch_1.md (exact f / d before percentiles), new boundary fixture, fixtures B 10,000
  13/13 PASS, verdict.py + score.py re-run on results/smoke. Files changed: code/verdict.py, code/test_fixtures.py,
  results/fixtures.txt, results/smoke/{verdict.log, registered_verdict.json, item_table.jsonl, smoke.md}, report.md.
  Full GPU jobs not touched. Nothing outside the experiment folder.
- 2026-12-09 exec_3: write-up only (no run, no GPU): filled Breakdown and outputs from results/, Cleanup, status done. Files changed: report.md only.

## Breakdown and outputs
Full run: 175 / 152 / 200 / 200 questions (trec_coarse / trec_fine / banking77 / clinic150) = 727 per arm, 3 arms
(fp16, knapsack, s0le), 2181 outputs rows. Sources: results/metrics.json, breakdown.json, item_table.jsonl, outputs.jsonl.
The registered rule's output is in results/registered_verdict.json and results/logs/verdict.log (score.py output in verdict.json, not opened here).
Registered quantities (metrics.json, B 10,000, seed 55): gap_raw = 41 (K-only minus S-only constrained-correct questions);
f (share of the gap removed) S / L / J = 0.049 / 0.122 / 0.098, d = 0.049 / 0.146 / 0.122; 95% bounds f S [-0.192, 0.216],
L [-0.143, 0.405], J [-0.122, 0.379]; d S [0.000, 0.163], L [0.000, 0.316], J [0.019, 0.290]. Registered verdict field: HOLD, passed [].

### Constrained accuracy per arm and task (raw label scores; K = knapsack, S = s0le, F = fp16)
| task | n | F | K | S | K-only | S-only |
|---|---|---|---|---|---|---|
| trec_coarse | 175 | 0.680 | 0.789 | 0.674 | 22 | 2 |
| trec_fine | 152 | 0.586 | 0.612 | 0.507 | 17 | 1 |
| banking77 | 200 | 0.910 | 0.910 | 0.910 | 2 | 2 |
| clinic150 | 200 | 0.925 | 0.940 | 0.915 | 5 | 0 |
| all | 727 | 0.791 | 0.827 | 0.770 | 46 | 5 |
q_in_demos = true: 6 questions (all arms correct, 1.0); q_in_demos = false: 721 (F 0.789, K 0.825, S 0.768).
Gap by class: trec_coarse K-only per gold class 0:0, 1:2, 2:5, 3:5, 4:5, 5:5 (of 9/33/34/33/33/33 questions);
trec_fine K-only in 13 of 42 classes (max 3, class 27 of 5 questions); banking77 2 classes of 77 (1 each);
clinic150 5 classes of 151 (1 each). The gap sits in the two TREC tasks (39 of 46 K-only); banking77 is symmetric (2 / 2).
(By-class numbers computed from item_table.jsonl gold_class; not in breakdown.json.)

### Transferred and reported corrections (accuracy on all 727, constrained)
| correction | F | K | S |
|---|---|---|---|
| raw | 0.791 | 0.827 | 0.770 |
| transferred S (semantic offset) | 0.798 | 0.824 | 0.770 |
| transferred L (literal offset) | 0.790 | 0.827 | 0.777 |
| transferred J (joint) | n/a | 0.828 | 0.777 |
| full-offset S / L (reported) | 0.798 / 0.790 | 0.823 / 0.820 | 0.774 / 0.770 |
| per-item contextual calibration | 0.785 | 0.803 | 0.766 |
| Batch Calibration S / L (reported) | 0.790 / 0.787 | 0.823 / 0.818 | 0.776 / 0.770 |
Transferred corrections, per task, K / S accuracy (metrics.json per_task): trec_coarse S 0.777 / 0.669, L 0.783 / 0.674,
J 0.783 / 0.674 (raw 0.789 / 0.674); trec_fine S 0.612 / 0.513, L 0.618 / 0.533, J 0.625 / 0.533 (raw 0.612 / 0.507);
banking77 S 0.910 / 0.910, L 0.910 / 0.915, J 0.915 / 0.915; clinic150 S 0.940 / 0.915, L 0.940 / 0.915, J 0.935 / 0.915.
Reported gap after correction / f vs raw: full-S 35 / 0.146, full-L 36 / 0.122, per-item 27 / 0.341, batch-S 34 / 0.171,
batch-L 35 / 0.146 (metrics.json "reported"). Items whose correctness flips under the transferred corrections (tied-pair
changes, metrics.json tied_changes): S K +1/-2, S-arm +1/-3; L K +4/-1, S-arm +3/-3; J K +4/-2, S-arm +3/-4.
Content-free calibration KL to uniform (mean per task, F / K / S): trec_coarse 0.20 / 0.27 / 0.25; trec_fine 1.20 / 1.47 / 1.28;
banking77 1.20 / 1.96 / 1.88; clinic150 1.93 / 2.53 / 2.42. Knapsack is the largest in every task (flag cf_kl_ordering_knapsack_closest = false).
Per-item calibration lowers accuracy on K in clinic150 (0.940 -> 0.900) and trec_fine (0.612 -> 0.572); demonstration_dependent flag = true
(per-item f_vs_raw 0.341 >= 0.3).

### Generated outputs (production path)
- Format: all 2181 generations are " <digits>\n\n" (3-5 tokens; length counts fp16 3/4/5 = 215/442/70, K 216/439/72, S 213/439/75);
  0 empty or unparsable answers. First token is " " with log-prob ~0 and the runner-up <= -8.4 nats on every row.
- Production accuracy (parsed generation): F 0.792, K 0.824, S 0.777. Per task F / K / S: trec_coarse 0.674 / 0.789 / 0.686,
  trec_fine 0.599 / 0.599 / 0.539, banking77 0.910 / 0.915 / 0.900, clinic150 0.925 / 0.935 / 0.915.
- Parsed answer differs from the constrained argmax in F 12 (1.65%), K 17 (2.3%), S 30 (4.1%) of 727; mostly trec_fine
  (9 / 9 / 19) and trec_coarse (3 / 4 / 6). Among 42 production-discordant questions (net K-S 34), 78.6% have constrained = production;
  transferred S / L / J remove 3.0% / 6.1% / 3.0% of them.
- Flips between arms (trec_fine, constrained): questions 16, 19 are K-correct, F and S wrong with different wrong labels.
- Where the production and constrained answer differ (S arm): trec_coarse i=11 gold 2, raw argmax 2 (-0.93), generated " 1" (runner-up label 1 at -1.05); i=38 gold 2, raw 4 (-1.06), generated " 1" (label 1 at -1.19).

Examples (outputs.jsonl, real label scores):
- trec_fine i=16 (gold 49): knapsack win, pred 49, margin +2.75 (49 -0.21, 44 -2.96), gen " 49"; fp16 loss, pred 44, margin -2.75 (44 -0.52, 12 -2.43), gen " 44"; s0le loss, pred 44, margin -4.50 (44 -0.55, 17 -2.43), gen " 44".
- trec_fine i=19 (gold 18): knapsack win, margin +1.00 (18 -0.50, 27 -1.50); fp16 loss pred 44, margin -1.97 (44 -1.05, 16 -1.15, 27 -1.76); s0le loss pred 27, margin -3.84 (27 -0.98, 44 -1.30).
- trec_coarse i=0 (gold 3): knapsack win, margin +1.13 (3 -0.32, 2 -1.45); fp16 loss pred 2, margin -0.25 (2 -0.59, 3 -0.84), gen " 2"; fp16 is wrong under per-item calibration and correct under batch-L (outputs.jsonl correct_per_item 0, correct_batch_L 1).

### Smoke sub-block (32 questions per arm, not a result)
Smoke only (32 questions per arm, not a result):
constrained accuracy raw: fp16 0.500, knapsack 0.875, s0le 0.594; production (parsed greedy generation): fp16 0.500,
knapsack 0.906, s0le 0.594. Raw K-only / S-only per task: trec_coarse 4/0, trec_fine 3/0, banking77 1/0, clinic150 1/0
(the E-0053 items were chosen as discordant). Transferred corrections on the smoke: knapsack S 0.875, L 0.812, J 0.812;
s0le S / L / J 0.594 (unchanged). Per-item contextual calibration: knapsack 0.750, s0le 0.625, fp16 0.562.
Generated outputs: every smoke generation is " <digits>\n\n" (3-5 tokens; the first token is " " with log-prob ~0,
the runner-up >= 13.7 nats below); 0 parse failures in 96 rows; production prediction = constrained argmax on 7/10 of the
smoke production-discordant questions.
Examples (outputs.jsonl, real label scores):
- fp16 trec_coarse i=1 (win): gold 5, pred 5, margin +4.25 (top3 5 -0.03, 0 -4.28, 4 -4.41), gen " 5".
- fp16 trec_coarse i=0 (loss): gold 3, pred 2, margin -0.25 (2 -0.59, 3 -0.84), gen " 2".
- knapsack trec_coarse i=0 (win, where fp16 and s0le lose): gold 3, pred 3, margin +1.13 (3 -0.32, 2 -1.45); pred_S 3.
- knapsack trec_fine i=2 (loss): gold 45, pred 49, margin -0.75 (49 -1.14, 27 -1.46, 45 -1.89), gen " 49"; pred_S 49.
- s0le trec_coarse i=1 (win): gold 5, margin +4.38, gen " 5".
- s0le trec_coarse i=0 (loss): gold 3, pred 2, margin -0.50 (2 -0.49, 3 -0.99), gen " 2"; pred_S 2.

## Deviations from the prereg
- Label set: "the item's full label set" is implemented as str(0..n_labels-1) (HELMET maps classes to a permutation of
  these integers). It equals E-0053's set (labels found in the context) on all 96 smoke rows (ctx_labels_full is recorded
  per item for the full run). Does not change what the rows compare.
- Score rows `vs: none`: scripts/score.py reads "none" as a rival group name. per_unit.jsonl carries a zero-valued group
  "none" on the same units, so the paired difference equals the flag. The flag (from results/registered_verdict.json,
  the verdict of record) is repeated on every question (score.py notes "all units have the same value"). Does not
  change the comparison.
- Batch Calibration (reported arm f) is implemented on log-scores: subtract the held-out task mean of the arm's centred
  real label scores, in literal (batch_L) and semantic (batch_S) coordinates. Full-offset calibration (reported arm d) is
  the arm's own held-out mean centred content-free score, also in both coordinates. Reported only, not verdict rows.
- The demonstration-dependent reading is recorded when the verdict is not WIN and per-item calibration's pooled
  f_vs_raw >= 0.3 (point estimate; the prereg gives no number for this reading).
- Fixture "review_4 partial semantic (J restores none)": since J contains the semantic term, the fixture adds a spurious
  literal content-free term on s0le so J's net effect is 0 (f_J 0.00) while f_S = 0.34 straddles; verdict HOLD, not KILL.

## Problems / what a fix round needs
- None open. GPU 4 was busy at launch, so all three arms ran on GPU 7. E-0055-full-s0le never started (waited on zombie pid 60009) and was replaced by E-0055-full-s0le-r2 (jobs.jsonl: abandoned / done). The report quotes by-class numbers computed in exec_3 from item_table.jsonl; breakdown.json has only task / q_in_demos / all levels.

## Cleanup
- Deleted: code/__pycache__ (verdict.cpython-312.pyc, ~30 KB).
- exec_2: ran with PYTHONDONTWRITEBYTECODE=1 (no __pycache__); deleted its scratch copies (old fixtures.txt, score.py output) in the session scratchpad.
- Left on purpose: results/smoke/* (cited by smoke.md / the audit), results/raw/shards (being written by the running jobs).
- exec_3: created only inline Python (no files); deleted nothing. results/raw/shards kept (resume source for the scores; the audit reads them).
- No files created outside experiments/E-0055; no background processes left by this call.
