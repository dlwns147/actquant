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


# E-0099 exec_3 smoke (pre-lock fixes; no screen run, so no per_unit.jsonl / score.py check: there are no win / kill units yet)
Code hash (find code -type f | sort | xargs sha256sum | sha256sum, first 16): f099333535d1ae88. Sanity table: results/sanity3/table.md; per-arm JSON results/sanity3/*.sanity.json; one-item smokes results/smoke/x3/ (jobs E-0099-x3-smoke-dense, -dense2, -smoke-hybrid; passed before the full sanity jobs).

| check | expected | actual | tolerance |
|---|---|---|---|
| scorers on gold / empty (RULER x4 + 11 HELMET cells x 2 models, 20 items, results/probes/gold_tests3.json) | gold 1, empty 0 | gold 1.0 and empty 0.0 in all 26 cells (RULER run in a process that loaded the HELMET repo's data.py first) | 0 |
| HELMET infbench_mc empty output (before the guard) | 0 | 0.20 (exec_2 helmet.json) / 0.25 (this call, first run): gold letter 'A' normalises to '' | fixed, then 0.0 |
| RULER scorer ImportError (96 rows in exec_2) | none | none (4 tasks x 20 items) | 0 |
| B 1 vs max-B tokens (8 items x 1,024, per arm) | 8/8 identical | 8/8 in all 8 (model, arm) cells | 0 tokens |
| Tmax 4,096 vs 34,816 tokens | 8/8 | 8/8 in all 8 cells | 0 tokens |
| Tmax 34,816 vs long-input Tmax (40,960 dense / 65,536 hybrid) | 8/8 | 8/8 (dense kv4: OOM on A100-80GB, not run) | 0 tokens |
| stored K vs fake oracle, dense kv4 / kv2 (2 items) | 0 differing | 0 differing (K maxabs 0.0) | 0 |
| stored V vs fake oracle, dense kv4 / kv2 (2 items) | 0 differing | NOT met: 1 row (one head x one position, 128 values) differs in 4 of 72 (kv4) and 2 of 72 (kv2) layer-item pairs; maxabs 0.20 / 0.10 | 0 |
| stored K / V vs fake oracle, hybrid kv4 / kv2 (2 items, 8 attention layers) | 0 differing | 0 differing | 0 |
| longest eligible LongBench v2 item at its limit, both calls | runs | dense (fp, kv2) and hybrid (kv2, kv4) ran both calls, 1,024 + 128 tokens | - |

Known-answer contrast (scorer arms differ by a known amount): gold outputs vs empty outputs on infbench_mc, 20 items: registered difference mean(gold - empty) = 1.0 - 0.0 = +1.0; measured 1.0 (after the guard); before the guard 1.0 - 0.25 = +0.75, so the unguarded scorer would have shrunk a gold-vs-empty gap by 0.25.
