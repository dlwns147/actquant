# E-0081 tables (finalize81.py; facts only; w4 = E-0068 a4 reused rows, bf16 = E-0068 a0)

| arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | nothink_greedy | 300 | 0.897 | 0.033 | 0.000 | 398 / 360 | - (0) | 11.75 | 0.109 | correct 269, wrong_number 21, cap_nothink 10 |
| bf16 | nothink_sample | 300 | 0.887 | 0.043 | 0.000 | 420 / 377 | - (0) | 11.50 | 0.116 | correct 266, wrong_number 21, cap_nothink 13 |
| bf16 | think_sample | 300 | 0.827 | 0.143 | 0.000 | 6133 / 4214 | 2954 (257) | 6.12 | 0.439 | correct 248, cap_open_think 43, wrong_number 9 |
| w4 | nothink_greedy | 300 | 0.867 | 0.070 | 0.000 | 426 / 372 | - (0) | 10.88 | 0.129 | correct 260, cap_nothink 21, wrong_number 19 |
| w4 | nothink_sample | 300 | 0.867 | 0.073 | 0.000 | 453 / 400 | - (0) | 10.50 | 0.130 | correct 260, cap_nothink 22, wrong_number 18 |
| w4 | think_sample | 300 | 0.807 | 0.170 | 0.000 | 6554 / 4458 | 3090 (253) | 5.25 | 0.474 | correct 242, cap_open_think 47, wrong_number 7, cap_after_think 4 |
| w4-awqclip | nothink_greedy | 300 | 0.890 | 0.037 | 0.000 | 386 / 351 | - (0) | 10.12 | 0.134 | correct 267, wrong_number 22, cap_nothink 11 |
| w4-awqclip | nothink_sample | 300 | 0.870 | 0.060 | 0.000 | 418 / 369 | - (0) | 9.81 | 0.144 | correct 261, wrong_number 21, cap_nothink 18 |
| w4-awqclip | think_sample | 300 | 0.700 | 0.290 | 0.013 | 8257 / 6551 | 3679.0 (216) | 4.38 | 0.521 | correct 210, cap_open_think 84, cap_after_think 3, wrong_number 3 |

## Paired (w4-awqclip - ref)

| endpoint | metric | ref | n | arm | ref value | diff | 95% CI | arm-only / ref-only | sign p |
|---|---|---|---|---|---|---|---|---|---|
| nothink greedy | correct | w4 | 300 | 0.890 | 0.867 | +0.023 | [-0.007, +0.053] | 15 / 8 | 0.21 |
| nothink greedy | correct | bf16 | 300 | 0.890 | 0.897 | -0.007 | [-0.033, +0.020] | 7 / 9 | 0.804 |
| nothink greedy | cap | w4 | 300 | 0.037 | 0.070 | -0.033 | [-0.063, -0.007] | 5 / 15 | 0.0414 |
| nothink greedy | cap | bf16 | 300 | 0.037 | 0.033 | +0.003 | [-0.017, +0.023] | 5 / 4 | 1 |
| nothink greedy | loop | w4 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | bf16 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | tokens | w4 | 300 | 385.713 | 426.237 | -40.523 | [-59.197, -23.373] | 92 / 198 | 4.53e-10 |
| nothink greedy | tokens | bf16 | 300 | 385.713 | 398.370 | -12.657 | [-27.533, +2.460] | 105 / 185 | 3.05e-06 |
| nothink sample | correct | w4 | 300 | 0.870 | 0.867 | +0.003 | [-0.027, +0.030] | 10 / 9 | 1 |
| nothink sample | correct | bf16 | 300 | 0.870 | 0.887 | -0.017 | [-0.047, +0.013] | 8 / 13 | 0.383 |
| nothink sample | cap | w4 | 300 | 0.060 | 0.073 | -0.013 | [-0.040, +0.010] | 6 / 10 | 0.454 |
| nothink sample | cap | bf16 | 300 | 0.060 | 0.043 | +0.017 | [-0.010, +0.047] | 12 / 7 | 0.359 |
| nothink sample | loop | w4 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | bf16 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | tokens | w4 | 300 | 418.393 | 452.683 | -34.290 | [-53.620, -16.863] | 104 / 184 | 2.82e-06 |
| nothink sample | tokens | bf16 | 300 | 418.393 | 420.017 | -1.623 | [-19.380, +14.803] | 114 / 176 | 0.000325 |
| think sample | correct | w4 | 300 | 0.700 | 0.807 | -0.107 | [-0.153, -0.060] | 12 / 44 | 2.09e-05 |
| think sample | correct | bf16 | 300 | 0.700 | 0.827 | -0.127 | [-0.180, -0.077] | 17 / 55 | 8.14e-06 |
| think sample | cap | w4 | 300 | 0.290 | 0.170 | +0.120 | [+0.070, +0.170] | 49 / 13 | 4.82e-06 |
| think sample | cap | bf16 | 300 | 0.290 | 0.143 | +0.147 | [+0.093, +0.200] | 61 / 17 | 5.66e-07 |
| think sample | loop | w4 | 300 | 0.013 | 0.000 | +0.013 | [+0.003, +0.027] | 4 / 0 | 0.125 |
| think sample | loop | bf16 | 300 | 0.013 | 0.000 | +0.013 | [+0.003, +0.027] | 4 / 0 | 0.125 |
| think sample | tokens | w4 | 300 | 8257.080 | 6554.023 | +1703.057 | [+1101.917, +2311.267] | 151 / 111 | 0.0158 |
| think sample | tokens | bf16 | 300 | 8257.080 | 6132.770 | +2124.310 | [+1424.517, +2803.720] | 178 / 96 | 8.28e-07 |

## Reference rerun (E-0076 runner, a4 weights, first batch) vs reused E-0068 a4 rows

| cell | n | identical token ids | same correct | same failure type | acc rerun | acc reused | first divergence (token index) |
|---|---|---|---|---|---|---|---|
| nothink_greedy | 100 | 100 | 100 | 100 | 0.890 | 0.890 | [] |
| nothink_sample | 100 | 100 | 100 | 100 | 0.850 | 0.850 | [] |
| think_sample | 50 | 50 | 50 | 50 | 0.920 | 0.920 | [] |

## Relative output error vs BF16 (mean over layers), per linear type; w4 = E-0068 AWQ-scale + GPTQ

| set | mean | median | frob | NLL | linear_attn.in_proj_qkv | linear_attn.in_proj_z | linear_attn.out_proj | mlp.down_proj | mlp.gate_proj | mlp.up_proj | self_attn.k_proj | self_attn.o_proj | self_attn.q_proj | self_attn.v_proj |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4-awqgptq(E-0068) | 0.0038 | 0.0035 | 0.1237 | 2.1073 | 0.0021 | 0.0012 | 0.0070 | 0.0056 | 0.0021 | 0.0050 | 0.0029 | 0.0049 | 0.0009 | 0.0036 |
| w4-awqclip | 0.0059 | 0.0056 | 0.1022 | 2.1518 | 0.0036 | 0.0023 | 0.0093 | 0.0083 | 0.0033 | 0.0071 | 0.0063 | 0.0127 | 0.0018 | 0.0062 |
| ratio clip / w4 |  |  |  |  | | 1.690 | 1.931 | 1.335 | 1.467 | 1.569 | 1.411 | 2.173 | 2.624 | 2.024 | 1.722 |
