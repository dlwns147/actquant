# E-0074 smoke (exec_1, 2026-12-09)

## Sanity tests (code/test_e74.py, CPU) -> results/smoke/tests.log: ALL_PASS (35 checks)
| test | expected | actual | tolerance |
|---|---|---|---|
| MATH equivalence, 13 cases (tfrac/dfrac, tuples, 0.5 = \frac12, 1/2, x=3, 10\%, 1,000, sqrt2, pmatrix; 3 negatives) | as listed | all as expected | exact |
| typing: correct / wrong_answer / no_boxed / cap_open_think / cap_after_think / stop_open_think / EOS in cap slot | 7 types | all as expected | exact |
| dev items | 100 unique ids, 0 missing gold | 100 / 0 | exact |
| U / F / S pack-unpack = fake-quant output (layer 0, B 2) | True | True x3 | bit-exact |
| U / F / S measured bytes = formula (layer 0, B 2) | 753,664 / 737,280 / 884,736 | same | exact |
| relative state error falls with bits (random row-scaled state) | decreasing | U 5b .054 > 6b .026; F 4b .114 > 8b .0064; S 4b .114 > 8b .0064 | strict |
| total bytes <= GGA@44+PW-S8 (9,088,096 B = 5.778 b/v) and >= 99.9% of it | yes | U 9,086,976; F 9,084,928; S 9,084,928 | <= budget |
| F and S protected sets | 293 / 293, disjoint | 293 / 293 / overlap 0 | exact |

## Production runner smoke (code/smoke.sh; 2 dev items, cap 1,024, bs 2; code_rev ab1f87edcfaccb81)
Runs: E-0074-smoke-g1 (bf16, gpw greedy), -g6 (F, S greedy), -g7 (U greedy, F sample): all EXIT 0.
All 12 rows cap_open_think at 1,024 (expected at this cap on MATH thinking). Measured packed bytes at store 64:
U / F / S 5.776-5.777 b/v (= formula), gpw base 4.747 b/v + queue formula = 5.778; roundtrip_ok_all true.
Item 416 tails are coherent math text in every arm (bf16 / F / gpw quoted in report.md).
analysis.py on results/smoke -> per_unit.jsonl, metrics.json, table.md (results/smoke/analysis.log).

## score.py (python scripts/score.py experiments/E-0074 --results results/smoke)
verdict "none", problems ["no ```predictions block with rows in prereg.md"] (feasibility prereg: no win / kill rows by
design, so no row can show a value), lock_ok true, prereg sha256 df30ae27461e62ba987c59790466ff9559afee29a639383ad178b108522da877.

## Known-answer contrast (code/known_answer.py -> results/smoke/known_answer/)
Synthetic outcomes on 100 ids: F correct on 50, S on 40 (subset), gpw on 45 (subset of F). Expected F - S acc +0.10
(10 / 0), cap_open_think -0.10, hw95 at 300 = 0.0341; F - gpw +0.05 (5 / 0), hw 0.0248.
Actual: F - S +0.10 (10 / 0), cot -0.10, hw 0.034; F - gpw +0.05 (5 / 0), hw 0.025. Conditions (a), (b) met as expected. Exact.

## Code hash
find code -type f | sort | xargs sha256sum | sha256sum (inside experiments/E-0074), after launch.sh / finalize.sh /
known_answer.py were added (run_dev.py, mathscore.py, mathitems.py, analysis.py unchanged since the smoke):
0363fce8f960c005d4aa10e4b47c9ce396ef155a02b4306043d4b8c86d552c90
