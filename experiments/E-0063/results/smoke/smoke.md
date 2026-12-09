# E-0063 smoke (exec_1, 2026-12-09)

## Sanity test (code/sanity.py -> results/smoke/sanity.json; GPU 7; PASS)
| check | expected | actual | tolerance |
|---|---|---|---|
| S1 rtn8 quantizer == hybridquant fake_quant int8 g128 (random + heavy-tailed tensors) | equal | equal | exact |
| S2 pack -> unpack == fake-quantized state (rtn8, weyl8, ef8, ef62, weyl644) | equal | all equal | exact |
| S2 measured bits/value rtn8 / weyl8 / ef8 / ef62 / weyl644 (2 of 32 heads at 7 bit) | 8.375 / 8.375 / 24.375 / 8.375 / 6.4375 | 8.375 / 8.375 / 24.375 / 8.375 / 6.4375 | exact |
| S3 fp-arm hook vs no hook, Qwen3.5-4B, prefill + 16 greedy steps, max abs logit diff | 0 | 0.0 | exact |
| S3 rtn8 arm vs hybridquant quantized_cache(state int8) (E-0054's RTN-8), max abs logit diff | 0 | 0.0 | exact |
| (info) rtn8 vs fp / weyl8 vs fp max abs logit diff over 17 positions | - | 0.383 / 1.25 | - |

## Known-answer contrast (sub-step update erasure)
One 128-value group on a fixed 8-bit grid (end points pinned at -1, 1, step 2/255); before each of 200 stores every
interior value gets +0.1 step. RTN rounds S + 0.1 step back to S every store, so the accumulated write (20 steps) is
erased; Weyl dither is unbiased. Expected: RTN error 20 steps, Weyl error <= ~1 step, difference RTN - Weyl ~ +19..20
steps (sign +). Actual: RTN 20.000, Weyl 1.228, difference +18.77 (PASS).

## Production path, 1 dev item (GSM8K train idx 51) x 6 arms, cap 4096, bs 1, six jobs sharing GPU 7
Run ids E-0063-smoke-{rtn8,weyl8,ef8,ef62,pace48,weyl644}, all rc 0. finalize.py -> per_unit.jsonl (24 rows),
outputs.jsonl, metrics.json, table.md.

| arm | correct | tokens | failure type | measured bits/value |
|---|---|---|---|---|
| rtn8 | 0 | 4096 | capped_open_think | 8.375 (packed) |
| weyl8 | 1 | 3035 | correct | 8.375 (packed) |
| ef8 | 1 | 2088 | correct | 24.375 (packed) |
| ef62 | 0 | 4096 | capped_open_think | 8.375 (packed) |
| pace48 | 1 | 1772 | correct | 6.4375 (statequant report formula) |
| weyl644 | 0 | 3309 | wrong_number+loop (repeat ratio 0.77; cut at a model-emitted <|endoftext|>) | 6.4375 (packed) |

`python scripts/score.py experiments/E-0063 --results results/smoke`: verdict "none", problems: only
"no ```predictions block with rows in prereg.md" (feasibility prereg: no win / kill rows, by design), lock_ok true.

Code hash (find code -type f | sort | xargs sha256sum | sha256sum) at the smoke: 571b1a97c312e604 (smoke jobs' code_rev);
at the full launch 7141398500585403 (adds launch.sh, finalize.sh, finalize.py, smoke.sh); after the launch finalize.py
gained the "+loop" failure tag: 8cb0eba5d4741df8 (re-run on the smoke outputs; run_dev.py / arms.py unchanged since the smoke).
