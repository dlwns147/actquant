# E-0086 tables (finalize86.py; facts only; w4 = E-0068 a4 reused rows, bf16 = E-0068 a0, w4-awqclip = E-0081 reused rows)

| arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| w4-awqonly | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 421 / 421 | - (0) | 12.69 | 0.081 | correct 2 |
| w4-awqonly | nothink_sample | 2 | 1.000 | 0.000 | 0.000 | 452 / 452 | - (0) | 11.56 | 0.112 | correct 2 |
| w4-awqonly | think_sample | 2 | 0.500 | 0.500 | 0.000 | 1615 / 1615 | 946 (1) | 7.38 | 0.346 | correct 1, cap_open_think 1 |
| w4-awqclipstd | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 413 / 413 | - (0) | 11.19 | 0.115 | correct 2 |
| w4-awqclipstd | nothink_sample | 2 | 0.500 | 0.500 | 0.000 | 703 / 703 | - (0) | 8.56 | 0.223 | correct 1, cap_nothink 1 |
| w4-awqclipstd | think_sample | 2 | 0.500 | 0.500 | 0.000 | 1617 / 1617 | 921 (1) | 7.44 | 0.332 | correct 1, cap_open_think 1 |

## Paired (arm - ref); clip effect = w4-awqclipstd - w4-awqonly, GPTQ effect = w4 - w4-awqonly

| endpoint | metric | arm | ref | n | arm value | ref value | diff | 95% CI | arm-only / ref-only | sign p |
|---|---|---|---|---|---|---|---|---|---|---|
| nothink greedy | correct | w4-awqclipstd | w4-awqonly | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | cap | w4-awqclipstd | w4-awqonly | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w4-awqclipstd | w4-awqonly | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | tokens | w4-awqclipstd | w4-awqonly | 2 | 413.000 | 421.000 | -8.000 | [-66.000, +50.000] | 1 / 1 | 1 |
| nothink sample | correct | w4-awqclipstd | w4-awqonly | 2 | 0.500 | 1.000 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | cap | w4-awqclipstd | w4-awqonly | 2 | 0.500 | 0.000 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink sample | loop | w4-awqclipstd | w4-awqonly | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | tokens | w4-awqclipstd | w4-awqonly | 2 | 703.000 | 452.500 | +250.500 | [-96.000, +597.000] | 1 / 1 | 1 |
| think sample | correct | w4-awqclipstd | w4-awqonly | 2 | 0.500 | 0.500 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | cap | w4-awqclipstd | w4-awqonly | 2 | 0.500 | 0.500 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w4-awqclipstd | w4-awqonly | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | tokens | w4-awqclipstd | w4-awqonly | 2 | 1617.000 | 1615.000 | +2.000 | [+0.000, +4.000] | 1 / 0 | 1 |

## Relative output error vs BF16 (mean over layers), per linear type

| set | mean | frob | NLL | linear_attn.in_proj_qkv | linear_attn.in_proj_z | linear_attn.out_proj | mlp.down_proj | mlp.gate_proj | mlp.up_proj | self_attn.k_proj | self_attn.o_proj | self_attn.q_proj | self_attn.v_proj |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4-awqgptq(E-0068) | 0.0038 | 0.1237 | 2.1073 | 0.0021 | 0.0012 | 0.0070 | 0.0056 | 0.0021 | 0.0050 | 0.0029 | 0.0049 | 0.0009 | 0.0036 |
| w4-awqonly | 0.0071 | 0.1046 | 2.1529 | 0.0041 | 0.0026 | 0.0124 | 0.0091 | 0.0038 | 0.0081 | 0.0076 | 0.0199 | 0.0021 | 0.0071 |
| w4-awqclipstd | 0.0060 | 0.1033 | 2.1614 | 0.0041 | 0.0023 | 0.0093 | 0.0083 | 0.0033 | 0.0071 | 0.0075 | 0.0127 | 0.0021 | 0.0062 |
