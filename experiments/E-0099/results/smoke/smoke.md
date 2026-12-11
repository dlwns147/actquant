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
