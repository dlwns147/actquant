# E-0076 smoke (2026-12-09, exec_2, after the launch_1 fix round)
Code hash (find code -type f | sort | xargs sha256sum | sha256sum, in experiments/E-0076): ca5592f573d9fe0d353e96258d810d4c56aa05642bb3b7351e80a7683f576cbe

## Sanity (results/smoke/sanity.json, g128 sets; results/sanity.json, all sets including both g32)
| test | expected | actual | tolerance | result |
|---|---|---|---|---|
| E-0068 W4 vs W3 (AWQ+GPTQ), mean relative output error, 200 linears, shared BF16 inputs | W4 < W3 | 0.0038 < 0.0177 | 0 | pass |
| awqclip W3 vs W2, same measure | W3 < W2 | 0.0223 < 0.0922 | 0 | pass |
| AutoRound W3 vs W2, same measure | W3 < W2 | 0.0277 < 0.1378 | 0 | pass |
| distinct values per group, every set | <= 2^b | W4 16, W3 8, W2 4 | 0 | pass |
| BF16 NLL (wikitext-2 test, 8 x 2048) below every quantized set | lowest | bf16 2.103; lowest quantized 2.107 (W4) | 0 | pass |
| weights loaded by each arm's run = weights measured by sanity (sha256 of the first 16 MiB) | equal, all arms | equal, all arms (finalizer check) | 0 | pass |

## Production runner: 2 train items x the five primary arms x {nothink greedy 1K, nothink sample 1K, think sample}
Thinking cap 2048 for every cell, the cap of E-0068's W4 / BF16 smoke rows (launch_1 issue 2). Both AutoRound arms here load the
registered 200-iteration weights. finalize76.py: exit 0, 171 per_unit rows, no problems.
score.py --results results/smoke: lock_ok true; its only problem is "no predictions block" (measurement prereg, by design).

## Refusal tests (code/selftest76.py; output in selftest.txt): 14 of 14 pass
Intact smoke data is accepted. Each planted fault is refused with nothing written: missing W4, BF16 or w3-awqgptq file; thinking cap
1024 against 2048; wrong split; one row short; no sanity file; a missing linear type; other weights loaded; another state rule. The gate
check reports an empty first stage, a missing arm and a missing g32 fallback.

## Known-answer contrast (the paired formula finalize76.py uses)
1. Synthetic: 10 items, arm correct on 0-5, ref correct on 0,1,2,9: expected +0.2, arm-only 3, ref-only 1. Got the same (exec_1; formula unchanged).
2. Smoke rows: w2-awqclip greedy 0/2 against w4 2/2: expected -1.0, 0 / 2. Got -1.000, 0 / 2.

ar_it2.log here is exec_1's local W2 AutoRound dry run (2 iterations, 16 samples). It is no registered arm; its weights are deleted.
