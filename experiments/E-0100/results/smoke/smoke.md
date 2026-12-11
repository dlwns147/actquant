# E-0100 exec_1 probe sanity (job 1754185, RTXPro6000, sdpa, code hash bf62718b72e693e2); raw: sanity.json, bytes.json, ../logs/E-0100-sanity.log
| check | expected | actual | tolerance |
|---|---|---|---|
| R run twice (4 traces x 8 samples, t = 2K, 384 steps) | 0 rows differ | 0; margins, entropies equal | exact |
| same-format switch (KV split at 1,024 into two 4-bit segments; identity state store on 24 layers) vs R | 0 rows differ | 0; margins, entropies equal | exact |
| KV2 stored values vs switch-rule reference (rows 0, 31) | 0 mismatches | 0 of 28,835,840 each | exact |
| GGA@44 decode(packed) vs fit_codes value (every store, arm S) | 0 mismatches | 0 of 25,769,803,776 | exact |
| known answer: K and S differ from R | rows differ | 32/32 and 32/32 | - |
| known answer: allocator bytes freed per seq, K (n2 1,760) / S (4 layers) | 7,208,960 / 7,143,680 | 7208960 / 7143616 | 0.1% |

No per_unit.jsonl / score.py smoke: prereg not locked, this call is a probe (no full run).
