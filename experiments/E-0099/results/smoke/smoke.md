# E-0099 exec_1 smoke (pre-lock probe: no locked prereg, so scripts/score.py and per_unit.jsonl do not apply)

| check | expected | actual | tolerance |
|---|---|---|---|
| 11 scorers on 20 gold outputs each (results/probes/gold_tests.json) | 1.0 | 1.0 on all 11 | none |
| LiveCodeBench harness, 20 problems (10 call-based, 10 stdin; results/probes/sandbox/lcb_gold.json) | 1.0 | 1.0 | none |
| known-answer contrast: gold vs empty / no-op answer | 1.0 vs 0.0 (difference +1.0) | +1.0 on all 12 tasks | none |
| packed KV3, dense engine93sw (A100-80GB), 2 long-input + 1 thinking item | runs | ran; 29,952 KV bytes/token | - |
| packed KV3, hybrid engine93hq (RTXPro6000), same | runs | ran | - |
| analysis code on the smoke rows (job E-0099-smoke-post; results/smoke/throughput.md) | runs | ran | - |

Code hash at hand-over: 23c4a0aedc2ccc57 (post99.py gained the OUT/THR switch and the report append after the GPU smoke; thr99.py gained --think_cap after it).

## exec_2 (pre-lock probe; no win / kill rows, so score.py does not apply)
- E-0099-x2-smoke-hybrid (kv3, B 2, 5 long-input items): passed, rc 0.
- E-0099-x2-smoke-dense (kv3, B 2, Tmax 40,960): FAILED, alloc OOM; fixed in thr299.py; not repeated before the full dense runs.
- HELMET known answers (HELMET post_process, 20 items per task): expected gold 1 / empty 0; actual values in results/probes/helmet.json.
- LiveCodeBench v5: 20/20 gold programs score 1, 0 empty programs score above 0, kinds {'fn': 10, 'stdin': 10}.
- code hash: 205b0b469c178f2b3abbb943a3260358bc1cf819460a601ed36276fc1208a9ec
