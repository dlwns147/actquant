| cell | n | correct | wrong_record | malformed (splice) | stops cap/eos/nl | mean n_gen | mean margin | mean gold first lp | wrong by position f/m/l | wrong rank dist | mean drift (all rec layers) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 9.00 | -0.00 | 0/0/0 | {} | 0.000 |
| s4_ing@8k | 1 | 0 | 0 | 1 (0) | 0/0/1 | 8.0 | -7.38 | -12.04 | 0/0/0 | {} | 1.027 |
| s3_ing@8k | 1 | 0 | 0 | 1 (0) | 0/0/1 | 33.0 | -3.94 | -10.86 | 0/0/0 | {} | 1.563 |
| s2_ing@8k | 1 | 0 | 0 | 1 (0) | 0/0/1 | 9.0 | -6.25 | -16.77 | 0/0/0 | {} | 1403.367 |
| s3_dec@8k | 1 | 0 | 1 | 0 (0) | 0/0/1 | 6.0 | -1.38 | -6.54 | 1/0/0 | {'-2-3': 1} | 0.366 |
| kv2@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 4.75 | -0.03 | 0/0/0 | {} | 0.000 |
| fp@32k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 9.50 | -0.00 | 0/0/0 | {} | 0.000 |
| s4_ing@32k | 1 | 0 | 0 | 1 (0) | 0/1/0 | 11.0 | -7.28 | -12.20 | 0/0/0 | {} | 1.364 |
| s3_ing@32k | 1 | 0 | 0 | 1 (0) | 0/0/1 | 13.0 | -4.74 | -12.26 | 0/0/0 | {} | 3.367 |
| s2_ing@32k | 1 | 0 | 0 | 1 (0) | 0/0/1 | 57.0 | -7.14 | -18.20 | 0/0/0 | {} | 738977995702003.375 |
| s3_dec@32k | 1 | 0 | 0 | 1 (0) | 0/0/1 | 32.0 | -2.88 | -7.09 | 0/0/0 | {} | 0.376 |
| kv2@32k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 5.81 | -0.03 | 0/0/0 | {} | 0.000 |

| cell | n | net | lower (250th) | upper (9,750th) | decision |
|---|---|---|---|---|---|
| s4_ing@8k | 1 | 0 | 0 | 0 | KILL (close this cell) |
| s3_ing@8k | 1 | 0 | 0 | 0 | KILL (close this cell) |
| s2_ing@8k | 1 | 0 | 0 | 0 | KILL (close this cell) |
| s3_dec@8k | 1 | 1 | 1 | 1 | KILL (close this cell) |
| kv2@8k | 1 | 0 | 0 | 0 | KILL (comparator only) |
| s4_ing@32k | 1 | 0 | 0 | 0 | KILL (close this cell) |
| s3_ing@32k | 1 | 0 | 0 | 0 | KILL (close this cell) |
| s2_ing@32k | 1 | 0 | 0 | 0 | KILL (close this cell) |
| s3_dec@32k | 1 | 0 | 0 | 0 | KILL (close this cell) |
| kv2@32k | 1 | 0 | 0 | 0 | KILL (comparator only) |

Ingestion increment s3_ing - s3_dec @32k: net 0 / 1, [0, 0]
