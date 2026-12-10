# E-0095 smoke (2026-12-10; code hash (find code -type f | sort | xargs sha256sum | sha256sum, inside experiments/E-0095) d19c64cf6f4de4b72dbf91461dc12a3dc42b1fac781a4b55e5652e35a65365a3)

## Sanity (results/sanity.json, code/sanity95.py; independent of the outcome)
| check | expected | actual | tolerance |
|---|---|---|---|
| awqonly: clipped linears, all 4 models | 0 | 0 / 0 / 0 / 0 | exact |
| awqclipstd: q_proj, k_proj, GDN in_proj_qkv unclipped, every other linear clipped (counts per type in sanity.json) | rule | rule holds, all 4 models | exact |
| decoder linears in each build | q35_4b 200, q35_2b 150, q3_4b 252, q3_17b 196 | same | exact |
| build dtype | bfloat16 | bfloat16 | exact |
| layer 0 awqonly vs awqclipstd tensors (same inputs): equal exactly for the unclipped types (in_proj_qkv; q_proj, k_proj) and different for clipped types | rule | rule holds | exact |
| deeper layers | NOT equal for unclipped types: the builds are sequential (layer i calibrated on the outputs of the quantized layers < i), so the clipped layers < i change the inputs of layer i | e.g. q35_2b in_proj_qkv: 1 of 18 tensors equal (layer 0 only) | fact, see Deviations |
| runner dtypes (hybrid, DTYPES line in logs/E-0095-smoke2.log) | no quantized KV / state | KV keys / values bfloat16, GDN conv_states bfloat16, GDN recurrent_states float32 (native fp32, unquantized), weights bfloat16 | fact (prereg says "state BF16": the native recurrent state is fp32) |
| runner dtypes (dense) | BF16 KV | kv buffers bfloat16, weights bfloat16, no state | exact |
| dense engine95 vs HF generate greedy, item 51 nothink 300 tokens, W4 awqonly weights | same tokens | q3_17b: 300 / 300 identical; q3_4b: first divergence at token 29 where the engine's own top1-top2 margin is 0.25 (one bf16 step at that logit size): near-tie, then different continuation (HF stops at 286, engine runs to 300) | tolerance: divergence only at a near-tie |
| finished completion scored correctly | correct | nothink: q35_4b items 51, 156 correct (gold 160, 21; answers 160, 21); q3_4b, q3_17b both correct; think q35_4b item 51: finished at 1243 tokens, answer 160 = gold, correct | exact |
| capped completion scored as cap | cap_open_think / cap_nothink, not correct | think cap 256 (all 4 models, 2 items): cap_open_think; q35_2b nothink item 156: cap_nothink at 1024 tokens | exact |
| finished THINKING completion on a dense model | (not obtained) | no dense thinking completion finished within 2048 tokens on the 2 smoke items; the finished-think scoring is exercised by q35_4b only. Dense think scoring uses the same score66 with the Qwen3 special ids (151668 / 151645 / 151643, asserted against the tokenizer); the pilot's 16K runs will contain finished dense thinking completions | recorded as open |

## Production scorer smoke (2 train items, awqonly, 4 models, think cap 2048 and 256, nothink greedy 1K)
Raw rows: results/smoke/raw/<model>/cap2048, cap256 (+ cap256b for q35_2b). Logs: E-0095-smoke-hyb2, E-0095-smoke-dense2, E-0095-smoke2 (jobs.jsonl; E-0095-smoke-hyb = same code before the dtype-log change, rows deleted; E-0095-smoke-dense = failed at import engine93, fixed in env.sh). 
results/smoke/per_unit.jsonl and metrics.json are written by code/finalize95.py --raw results/smoke/fin_raw --smoke_cap 2048, where fin_raw holds the real awqonly smoke rows as arm awqonly AND as arm awqclipstd (a COPY, not a real build) with ONE known change: q35_4b think item 51 (correct) set to wrong / cap_open_think.
`python scripts/score.py experiments/E-0095 --results results/smoke` (saved: results/smoke/score_smoke.json): verdict hold (n = 2 units, by design), problems [], lock_ok true; win row qwen35_2b/ours vs qwen35_2b/awqonly value 0.0 (ci [0, 0]), kill row qwen3_4b/ours vs qwen3_4b/awqonly value 0.0; each shown per level for factors model and endpoint.

## Known-answer contrast
Case: qwen35_4b think, items 51 and 156: awqonly = (correct, wrong) = 0.5; "ours" copy = (wrong, wrong) = 0.0. Registered difference (ours - awqonly, acc_think) predicted: 0.0 - 0.5 = -0.5, discordance 0.5, ours-only 0 / awqonly-only 1. Actual (results/smoke/tables.md): diff -0.500, CI [-1.000, 0.000], ours-only / awqonly-only 0 / 1, discordance 0.500, cap diff +0.500. Match (tolerance exact). The other three models (identical copies): diff 0.000.
Note: at n = 2 with zero discordance finalize95 prints NO HARM (zero-width interval); this is the rule applied to degenerate data, not a result.
