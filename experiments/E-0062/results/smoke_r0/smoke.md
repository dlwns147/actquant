# E-0062 smoke (12-09, gs15 GPU 3, run E-0062-smoke-r2, code_rev 20da1bf3aaf60c927af5093e04a3d95efc85cc0dbc09009050d1a21f9fe1cc63)

First attempt E-0062-smoke (rev 58de4529…) failed rc 1: fresh AWQ (E-0022's --w_method awq) crashes on transformers 5 in
quant/awq_utils/pre_quant.py:184 (`layer(inps, **kw)[0]`: tf5 decoder layers return a tensor, so [0] took calibration sample 0;
next layer: rotary size mismatch 32 vs 128). Fix in code/score62.py only (search_tf5 untouched): while run_awq runs, the Qwen3
decoder layer returns (out,) as in 4.51. r2 passed with it.

Code hash now (`find code -type f | sort | xargs sha256sum | sha256sum`): a87b9c2b044c538225d3e3dd2f0d5782c465129ac359d4315b19645100a667e5
= the smoke's rev plus code/smoke_check.py (analysis-only, written during the smoke) and minus code/__pycache__ (left by
known_answer.py importing finalize.py, deleted). Production files (score62.py, finalize.py, build_inputs.py, job.sh, launch.sh,
finalize.sh, smoke.sh) are byte-identical to the smoke's.

## Sanity test
| check | expected | actual | tolerance |
|---|---|---|---|
| P1 prompts rebuilt on gs15, input_sha256 vs E-0022 stored (6 tasks x 100) | 600/600 equal | 600/600 equal (results/sanity/prompt_<task>.json) | exact |
| smoke rows' input_sha256 vs panel | 24/24 | 24/24 (bad_hash 0) | exact |
| FP16 gold log-prob vs E-0022 stored, 4 items | within 0.1 nats | NOT RUNNABLE: E-0022 has no FP16 arm and stores no log-probs (top-20 raw logits only) | 0.1 nats |
| substitute: knap7 gs15 vs E-0022 A100 knap7 on 12 items: score | equal | 12/12 equal | exact |
| substitute: first-token top-1 id | equal | 12/12 equal | exact |
| substitute: gold-minus-top-1 first-token logit (shift-free margin) | equal | 10/11 equal (0.0 = gold is top-1), 1 differs: kilt_nq item 0, gs15 0.0 (gold ties the top-1 logit at bf16 resolution) vs A100 -0.5; 1 item gold not in top-20 on either | report |
| substitute: raw first-token logit difference on common top-20 tokens | small | max abs 0.31-1.75 per item (bf16 logits; top-1 logit gs15 0.1-1.25 lower on 11/12, +1.75 on 1) | report |
| generated text identical | report | 7/12; 4 of the 5 differences are the stop token: gs15 ends "\n\n" (id 271) where A100 ended "\n" (e.g. hotpotqa ' Istanbul\n\n' vs ' Istanbul\n'); json_kv 2/2 differ after the answer within the 100-token tail | report |
| FP16 J (fp16 model as both arms; bf16 KIVI-16 vs fp16 ref) | ~0 | J_gov 1.67e-4, J_wiki 1.80e-4, top-1 agree 0.983 | report |
| knap7 J (2 gov + 2 wiki windows) | > FP16 | J_gov 0.0467, J_wiki 0.0625, top-1 agree 0.815 | report |
Full rows: results/smoke/smoke_check.json.

## Production scorer on 2 items x 6 tasks x {fp16, knap7}
- per_unit.jsonl (48 lines: score + score_a100 + same_output, by task/config/budget), metrics.json, outputs.jsonl written.
- fp16 mean 0.833 (10/12), knap7 0.750 (9/12; A100 stored 9/12 on the same items).
- `python scripts/score.py experiments/E-0062 --results results/smoke`: verdict "none", problems ["no ```predictions block with rows in
  prereg.md"], lock_ok true. Expected: engineering prereg, no predictions block, no win / kill rows (results/smoke/score_out.txt).
- Throughput: AWQ build 388 s (fp16) / 374 s (knap7); 1.76 / 1.85 s per item; J 2+2 windows 3-6 s.

## Known-answer contrast (code/known_answer.py, results/sanity/known_answer.txt): pass
Synthetic gs15 rows on json_kv with knap7 = 60/100 and band_5.155_00 = 40/100 correct against the real stored A100 rows
(0.99 / 0.63): finalize gives acc 0.60 / 0.40 and gs15 - A100 = -0.39 / -0.23, equal to the hand values; Kendall tau-b:
identical ranking +1, reversed -1, one swapped pair of 4 = 0.6667 (= (5-1)/6).
