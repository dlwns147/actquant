# E-0050 smoke (E-0050-smoke3, gs15 GPU 0, RTXPro6000, tf5 image, sdpa)

Command: calib50.py --n_seg 2 --T 256 --t0 128 (mini calibration), then run50.py --n_items 2 --n_mech 2 --trace_len 192
--gen_len 160 --gen_items 2 --phases trace,tf,mech,gen; finalize50.py on the pulled results; score.py --results results/smoke.

## Sanity tests
| test | expected | actual | tolerance | pass |
|---|---|---|---|---|
| prereg sanity: gga4 - uni4 trace NLL on E-0049's 200 items / archived traces (E-0050-sanity2-s0..s6) | -0.01166 (E-0049) | see report.md (filled when the 7 shards end) | 0.002 | see report.md |
| q_step (new, returns code step) == E-0049 q_state output | 0 | 0.0 (max abs) | 0 | yes |
| E-0050's DP copy + E-0049 gga_cost + E-0049 pivots reproduces E-0049's gga4 / gga6 allocation | 0 mismatching heads | 0 / 0 | 0 | yes |
| mechanism: M1 residual-error norm fixed | within 2% | max dev 0.0 | 2% | yes |
| mechanism: M2 residual error reduced on every applied pair | 1.0 | 1.0 | - | yes |
| mechanism: M2 lost / reversed counts exact | 1.0 | 1.0 | exact | yes |
| mechanism: M2 change norm = M1 change norm on the same writeback | within 2% | max dev 0.0, share within 2% = 1.0 | 2% | yes |
| mechanism: M1 and M2 applied on the same (item, head, step) pairs | equal counts | 3037 = 3037 (75% of F; F = 16% of pairs) | exact | yes |

## Production scorer on 2 units
- per_unit.jsonl: 79 rows; metrics.json written; finalize50.py ok=True.
- `python scripts/score.py experiments/E-0050 --results results/smoke` -> verdict hold, problems [], lock_ok true; every win / kill
  row shows a value: trace_nll_4bit DIR-GGA +0.0222, DIR-ACC +0.0268, greedy_acc_4bit DIR-GGA 0.0, trace_nll_6bit DIR-GGA
  +0.0022, mech_m1_minus_m2_upper95 +0.0047, greedy_acc_4bit_upper95 0.0 (2 items, mini calibration: values carry no meaning).
  Full output: results/smoke/score.json.

## Code hashes (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0050)
- smoke3 ran code rev a3c57ff54fd72364 (jobs.jsonl).
- After smoke3 only code/finalize50.py changed (unit ids made unique per metric / level so score.py's breakdown does
  not mix levels); it was re-run on the smoke outputs above. No job runs it on gs15.
- Hash at full launch: see report.md.

## Timing read from the smoke (sets the full-run plan)
- tf: 5.0 s / item for 192 tokens x 9 rows (E-0049: 57 s for 2048 x 10 rows).
- mech: 15-16 s / item for 192 tokens x 3 rows -> mech uses the first 1024 decode tokens of each item (--mech_len 1024).
- gen: 12 s for 160 steps x 18 rows (2 items x 9 arms) = 75 ms / step.
- calibration: 2 segments x 128 decode steps in 37 s.
