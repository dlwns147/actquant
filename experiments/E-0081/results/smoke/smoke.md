# E-0081 smoke

code hash (find code -type f | sort | xargs sha256sum | sha256sum, in experiments/E-0081): b3209a793722d22071f199cdc8c9d07c727055f3fa484135fcc9dfec25c89a24 

## Sanity test (results/sanity.json, sanity76.py: BF16 vs E-0068 W4 vs w4-awqclip on shared inputs)

- expected: finite NLL; W4 sets' NLL within +0.10 of BF16 (2.1028); 200 linears, 10 types; <=16 distinct values per group (4-bit grid)
- actual: w4-awqclip NLL 2.1518 (+0.0491), E-0068 W4 2.1073 (+0.0045); n linears 200; types 10; max distinct 16 (distinct_ok True); tolerance 0.10 -> PASS
- rel Frobenius error clip 0.1022 vs W4 0.1237; rel output error mean clip 0.0059 vs W4 0.0038

## Production runner on the 2 train items (w4-awqclip; thinking cap 2048 as E-0076's smoke)

- nothink_greedy_cap: 51=0, 156=0
- nothink_greedy_correct: 51=1, 156=1
- nothink_greedy_loop: 51=0, 156=0
- nothink_greedy_tokens: 51=360, 156=304
- nothink_sample_cap: 51=0, 156=0
- nothink_sample_correct: 51=1, 156=1
- nothink_sample_loop: 51=0, 156=0
- nothink_sample_tokens: 51=394, 156=370
- think_sample_cap: 51=1, 156=1
- think_sample_correct: 51=0, 156=0
- think_sample_loop: 51=0, 156=0
- think_sample_tokens: 51=2048, 156=2048

score.py check: `python scripts/score.py experiments/E-0081 --results results/smoke` -> lock_ok true, verdict none, one problem 'no predictions block' (registered measurement prereg: no win / kill rows), per_unit.jsonl 24 lines.

## Known-answer contrast

- arm correct = {1,1,1,0}, ref = {1,0,1,0} (one item gained). Formula (paired difference arm - ref): expected +0.25, arm-only 1, ref-only 0. Actual: diff +0.25, arm-only 1, ref-only 0. PASS
- arm all 0 vs the same ref: expected -0.50, arm-only 0, ref-only 1. Actual: diff -0.50, 0, 2. PASS
- use-rule arithmetic (>= .03 and lower 95% > 0) on the first: diff .25 >= .03 true; CI lower of 4 items is not > 0 in general, so the rule needs the 300-item interval; finalize81.py writes use_rule from the thinking pair.
