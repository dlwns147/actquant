| cell | n | correct | wrong_record | malformed (splice) | stops cap/eos/nl | mean n_gen | mean margin | mean gold first lp | wrong by position f/m/l | wrong rank dist | mean drift (all rec layers) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 9.00 | -0.00 | 0/0/0 | {} | 0.000 |
| s4_ing@8k | 1 | 0 | 0 | 1 (0) | 1/0/0 | 64.0 | -4.25 | -9.47 | 0/0/0 | {} | 0.988 |
| s3_ing@8k | 1 | 0 | 0 | 1 (0) | 0/1/0 | 2.0 | -6.72 | -11.78 | 0/0/0 | {} | 1.633 |
| s2_ing@8k | 1 | 0 | 0 | 1 (0) | 0/0/1 | 21.0 | -5.26 | -15.04 | 0/0/0 | {} | 2557.972 |
| s3_dec@8k | 1 | 0 | 1 | 0 (0) | 0/0/1 | 6.0 | -1.38 | -6.54 | 1/0/0 | {'-2-3': 1} | 0.366 |
| kv2@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 4.75 | -0.03 | 0/0/0 | {} | 0.000 |
| fp@32k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 9.50 | -0.00 | 0/0/0 | {} | 0.000 |
| s4_ing@32k | 1 | 0 | 0 | 1 (0) | 0/0/1 | 46.0 | -2.12 | -9.08 | 0/0/0 | {} | 1.221 |
| s3_ing@32k | 1 | 0 | 0 | 1 (0) | 1/0/0 | 64.0 | -0.72 | -9.67 | 0/0/0 | {} | 165.396 |
| s2_ing@32k | 1 | 0 | 0 | 1 (0) | 0/0/1 | 2.0 | -2.18 | -18.40 | 0/0/0 | {} | 25986610566354.891 |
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
