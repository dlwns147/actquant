# E-0081 tables (finalize81.py; facts only; w4 = E-0068 a4 reused rows, bf16 = E-0068 a0)

| arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| w4-awqclip | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 332 / 332 | - (0) | 11.38 | 0.104 | correct 2 |
| w4-awqclip | nothink_sample | 2 | 1.000 | 0.000 | 0.000 | 382 / 382 | - (0) | 10.38 | 0.165 | correct 2 |
| w4-awqclip | think_sample | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | - (0) | 5.75 | 0.477 | cap_open_think 2 |

## Paired (w4-awqclip - ref)

| endpoint | metric | ref | n | arm | ref value | diff | 95% CI | arm-only / ref-only | sign p |
|---|---|---|---|---|---|---|---|---|---|

## Relative output error vs BF16 (mean over layers), per linear type; w4 = E-0068 AWQ-scale + GPTQ

| set | mean | median | frob | NLL | linear_attn.in_proj_qkv | linear_attn.in_proj_z | linear_attn.out_proj | mlp.down_proj | mlp.gate_proj | mlp.up_proj | self_attn.k_proj | self_attn.o_proj | self_attn.q_proj | self_attn.v_proj |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4-awqgptq(E-0068) | 0.0038 | 0.0035 | 0.1237 | 2.1073 | 0.0021 | 0.0012 | 0.0070 | 0.0056 | 0.0021 | 0.0050 | 0.0029 | 0.0049 | 0.0009 | 0.0036 |
| w4-awqclip | 0.0059 | 0.0056 | 0.1022 | 2.1518 | 0.0036 | 0.0023 | 0.0093 | 0.0083 | 0.0033 | 0.0071 | 0.0063 | 0.0127 | 0.0018 | 0.0062 |
| ratio clip / w4 |  |  |  |  | | 1.690 | 1.931 | 1.335 | 1.467 | 1.569 | 1.411 | 2.173 | 2.624 | 2.024 | 1.722 |
