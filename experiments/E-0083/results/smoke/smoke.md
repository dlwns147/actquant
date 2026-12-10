# Smoke, E-0083 (code hash of code/, first 16: 069b34872f424f70)
| check | expected | actual | tolerance |
|---|---|---|---|
| row-wise KIVI vs E-0068 Sess61, KV4 and KV2, one 32K item (sanity.json) | 0 differing values | 0 / 0 | 0 |
| row KV16 untouched by KIVI; the 3 state rows equal the B=1 state | 0 / 0 | 0 / 0 | 0 |
| known-answer contrast (code/known_answer.py: synthetic 50 items, 40 / 35 / 25 right) | 16-4 +.10, 4-2 +.20, 16-2 +.30, USABLE, n 392 | same | 0 |

The KIVI comparison covers the snapshot after a 32K prefill, not decode-time groups. The KV2 rounding is real: K relative error .21-.23.
Runs: E-0083-smoke-a, -b, 2 items per cell, 13 cells. Not smoked: mk3 / fwe / cwe / mv / ICL / MRCR at 128K.
`score.py --results results/smoke`: verdict none, problem "no predictions block" (the prereg registers none; cannot go away). lock_ok true.
Timing per item: 32K 10-14 s (two processes on the GPU; MRCR 22 s); 128K 46-48 s (one process). Peak 26.3 GiB per process at 128K.
