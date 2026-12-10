# E-0087 smoke (2026-12-10, gs15 GPU 3, both models at the same time on that GPU)
Code hash (find code -type f | sort | xargs sha256sum | sha256sum): ae3faf2938e75c9c1b308c24bfc90dda2233af69613084b885f9667d38863b10
Only finalize87.py and known_answer.py changed after the generation; both were rerun at this hash. The runners did not change.

| check | expected | actual | tolerance |
|---|---|---|---|
| known-answer contrast: FP [1,1,0,1] - KV2 [0,1,0,0] | +.50, 2 FP only / 0 KV2 only, 513 items for +-5 points | same | exact |
| no discordant pair, n = 40 | 39 items (floor: one discordant pair) | 39 | exact |
| label rule (5 cases), GPQA letter parser (7), stop / cap typing (6) | as listed in known_answer.out | all equal | exact |
| smoke rows | 2 items x 3 benchmarks x 2 models x 2 arms = 24 | 24, every cell has FP and KV2 rows | exact |

- Smoke cap 4,096 tokens (half cap 2,048), not 32,768, so that it ends in 10 min. 20 of 24 runs hit it. tables.md heads its columns 16K / 32K; here read 2K / 4K.
- **No GPQA smoke run finished**, so the letter scorer is checked only on the hand-made cases.
- Smoke items are not in the full run: MATH train 416 and 3702, GPQA rows 105 and 132, AIME 2025 items 0 and 1.
- Time, 4,096 steps, 6 rows, GPU shared by the two models: hybrid FP 195 s, KV2 230 s; dense FP 192 s, KV2 202 s.
- scripts/score.py: lock ok, verdict "none", one problem "no predictions block" (expected: the prereg is a measurement).
- Dense engine: the copy of E-0085's, whose sanity test is in E-0085/results/smoke/sanity.json. It was not repeated here.
Files: tables.md, examples.md, metrics.json, per_unit.jsonl, outputs.jsonl, known_answer.out, score.out; raw rows /SSD/actquant_rloop/E-0087/raw_smoke.
