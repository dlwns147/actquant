# E-0085 smoke
Code hash (find code -type f | sort | xargs sha256sum | sha256sum): ef6cefb09bf9078a04ccbfc389714ef2fc0d8a7b4e404194b2b92371e17f47f3

## Sanity (results/smoke/sanity.json): 10 stored E-0062 outputs
E-0062 stored no W4 + KV4 arm, so the check uses its knap7 rows (mixed bits, mixed groups, ThinK): 2 prompts x 5 tasks, greedy.
| check | expected | actual | tolerance |
|---|---|---|---|
| prompt sha256 = stored | 10 | 10 | 0 |
| E-0062's generate path: token ids = stored | 10 | 10 | 0 |
| E-0085 engine (own batched decode): token ids = stored | 10 | 9 | a miss only at a tied top-1 |
The miss is kilt_nq item 1: it diverges at token 1, where the engine's top-1 minus top-2 margin is 0.0 (exact tie).

## Known-answer contrast (code/known_answer.py)
arm [0,1,0,0] minus arm [1,1,0,1]: expected -0.5 with 0 wins, 2 losses; actual the same. MATH scorer types with Qwen3 token ids: 4 of 4 as expected.

## Production scorer (results/smoke/{per_unit.jsonl,metrics.json,outputs.jsonl,tables.md}); 2 items x 5 cells x 6 arms
scripts/score.py --results results/smoke: no data problems; its one "problem" is that a measurement prereg has no predictions block. lock_ok true.
Smoke items are MATH TRAIN dev items and long items of other seeds, so no full-run item was used.
