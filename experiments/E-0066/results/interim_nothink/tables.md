| group | n | acc | cap rate | loop rate | closed | med tok to </think> | med tok | margin med | ent | wall s/100 | GPU-h/300 | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2B_bf16_greedy_nothink1024 | 100 | 0.790 | 0.14 | 0.00 |  | None | 398.5 | 7.99 | 0.243 | 74 | 0.06 | 5.7 |
| 2B_bf16_sample_nothink1024 | 100 | 0.610 | 0.22 | 0.00 |  | None | 453.5 | 7.05 | 0.315 | 88 | 0.07 | 5.8 |
| 2B_kv2_sample_nothink1024 | 100 | 0.620 | 0.24 | 0.00 |  | None | 470.0 | 6.33 | 0.364 | 93 | 0.08 | 5.8 |
| 2B_rtn8_sample_nothink1024 | 100 | 0.570 | 0.33 | 0.00 |  | None | 545.5 | 6.22 | 0.368 | 73 | 0.06 | 6.5 |
| 2B_w3_sample_nothink1024 | 100 | 0.030 | 0.83 | 0.20 |  | None | 1024.0 | 3.99 | 0.666 | 92 | 0.08 | 8.4 |
| 4B_bf16_greedy_nothink1024 | 100 | 0.930 | 0.05 | 0.00 |  | None | 374.0 | 11.05 | 0.146 | 88 | 0.07 | 12.6 |
| 4B_bf16_sample_nothink1024 | 100 | 0.870 | 0.10 | 0.00 |  | None | 391.5 | 10.81 | 0.152 | 96 | 0.08 | 12.7 |

Failure types (ftype[+loop]: count)

- 2B_bf16_greedy_nothink1024: cap_nothink 14, correct 79, wrong_number 7
- 2B_bf16_sample_nothink1024: cap_nothink 22, correct 61, wrong_number 17
- 2B_kv2_sample_nothink1024: cap_nothink 24, correct 62, wrong_number 14
- 2B_rtn8_sample_nothink1024: cap_nothink 33, correct 57, wrong_number 10
- 2B_w3_sample_nothink1024: cap_nothink 63, cap_nothink+loop 20, correct 3, wrong_number 14
- 4B_bf16_greedy_nothink1024: cap_nothink 5, correct 93, wrong_number 2
- 4B_bf16_sample_nothink1024: cap_nothink 10, correct 87, wrong_number 3

| paired gap (arm - ref) | n | gap | SE | 95% CI (bootstrap) | z | arm-only / ref-only correct |
|---|---|---|---|---|---|---|
| 2B_bf16_greedy_nothink1024 - 2B_bf16_sample_nothink1024 | 100 | +0.180 | 0.050 | [+0.080, +0.280] | +3.60 | 23 / 5 |
| 2B_kv2_sample_nothink1024 - 2B_bf16_sample_nothink1024 | 100 | +0.010 | 0.052 | [-0.090, +0.110] | +0.19 | 14 / 13 |
| 2B_rtn8_sample_nothink1024 - 2B_bf16_sample_nothink1024 | 100 | -0.040 | 0.051 | [-0.140, +0.060] | -0.78 | 11 / 15 |
| 2B_w3_sample_nothink1024 - 2B_bf16_sample_nothink1024 | 100 | -0.580 | 0.050 | [-0.680, -0.480] | -11.69 | 0 / 58 |
| 4B_bf16_greedy_nothink1024 - 4B_bf16_sample_nothink1024 | 100 | +0.060 | 0.024 | [+0.020, +0.110] | +2.51 | 6 / 0 |

Decision rows: {"rows": [], "chosen_2B_rule": "nothink", "chosen_2B_and_4B_rule": "nothink", "nothink_gaps_2se": {"w3": true, "kv2": false, "rtn8": false}}
