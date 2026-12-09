# E-0062 smoke r1 (12-09, gs15 GPU 3, run E-0062-smoke-r1-12090728, code_rev d92835e5a5132c69cc9e66406c1c3d77cb826cb4fdfc151dd2c6f6bfc841aa70)

Prereg r1: weights from the AWQ table (w_method awq_table, save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16),
not a fresh AWQ per config. The r0 smoke (fresh AWQ + tf5 run_awq shim) is kept in results/smoke_r0/ and is superseded.

Code hash now (`find code -type f | sort | xargs sha256sum | sha256sum`): d92835e5a5132c69cc9e66406c1c3d77cb826cb4fdfc151dd2c6f6bfc841aa70
= the smoke's rev (code unchanged after the smoke; known_answer.py's __pycache__ deleted).

## Sanity test
| check | expected | actual | tolerance |
|---|---|---|---|
| P1 prompts rebuilt on gs15, input_sha256 vs E-0022 stored (6 x 100) | 600/600 | 600/600 (results/sanity/prompt_<task>.json, unchanged from r0) | exact |
| smoke rows' input_sha256 vs panel | 24/24 | 24/24 (bad_hash 0) | exact |
| FP16 gold log-prob vs E-0022 stored, 4 items | within 0.1 nats | NOT RUNNABLE: E-0022 has no FP16 arm and stores no log-probs (Deviation 1) | 0.1 nats |
| substitute: knap7 gs15 vs E-0022 A100 knap7, 12 items: score | equal | 12/12 equal | exact |
| substitute: first-token top-1 id | equal | 12/12 equal | exact |
| substitute: generated text identical | report | 12/12 identical (r0 fresh-AWQ path: 7/12) | report |
| substitute: gold-minus-top-1 first-token logit | equal | 10/11 equal; kilt_nq item 0: gs15 -0.875 vs A100 -0.5; 1 item gold outside top-20 on both | report |
| substitute: raw first-token logit diff on common top-20 | small | max abs 0.125-0.875 per item; top-1 logit differs by <= 0.5 (r0: up to 1.75) | report |
| FP16 J (2 gov + 2 wiki windows) | ~0 | J_gov 1.63e-4, J_wiki 1.67e-4, top-1 agree gov 0.987 | report |
| knap7 J (2 + 2 windows) | > FP16 | J_gov 0.0462, J_wiki 0.0614, top-1 agree gov 0.807 | report |
Full rows: results/smoke/smoke_check.json.

## Production scorer, 2 items x 6 tasks x {fp16, knap7}
- per_unit.jsonl, metrics.json, outputs.jsonl written (finalize.py).
- fp16 10/12 (miss: hotpotqa item 0 ' Istanbul', banking77 item 0 ' 27'); knap7 9/12 (A100 stored 9/12 on the same items, same items wrong).
- `python scripts/score.py experiments/E-0062 --results results/smoke`: verdict "none", problems ["no ```predictions block with rows in
  prereg.md"], lock_ok true (engineering prereg, no win / kill rows; results/smoke/score_out.txt).
- Timing (results/smoke/raw/timing.jsonl): config build (ev.sample from the table) **1.75 s (fp16), 0.64 s (knap7)**, was 393 / 374 s
  with fresh AWQ; one-time table FP16 master load at setup (12.9 GB, on GPU), setup 12 s. 1.78 / 1.85 s per item. J 2+2 windows 3-7 s
  (full 16+32 windows: 31 s in r0).

## Known-answer contrast (code/known_answer.py, rerun this call, output identical to results/sanity/known_answer.txt): pass
Synthetic gs15 rows on json_kv, knap7 = 60/100 and band_5.155_00 = 40/100 correct vs the real stored A100 rows (0.99 / 0.63):
finalize gives 0.60 / 0.40 and gs15 - A100 = -0.39 / -0.23 (= hand values); Kendall tau-b identical +1, reversed -1, one swap of 4 = 0.6667.
