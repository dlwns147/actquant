# E-0076 tables (finalize76.py; facts only; bf16 = E-0068 a0, w4 = E-0068 a4)

| arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 400 / 400 | - (0) | 12.50 | 0.110 | correct 2 |
| bf16 | nothink_sample | 2 | 1.000 | 0.000 | 0.000 | 446 / 446 | - (0) | 12.44 | 0.100 | correct 2 |
| bf16 | think_sample | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | - (0) | 5.81 | 0.482 | cap_open_think 2 |
| w4 | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 428 / 428 | - (0) | 12.19 | 0.096 | correct 2 |
| w4 | nothink_sample | 2 | 1.000 | 0.000 | 0.000 | 462 / 462 | - (0) | 11.50 | 0.119 | correct 2 |
| w4 | think_sample | 2 | 0.500 | 0.500 | 0.000 | 1766 / 1766 | 1098 (1) | 7.31 | 0.362 | correct 1, cap_open_think 1 |
| w3-awqgptq | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 324 / 324 | - (0) | 7.50 | 0.199 | correct 2 |
| w3-awqgptq | nothink_sample | 2 | 0.500 | 0.500 | 0.000 | 670 / 670 | - (0) | 6.19 | 0.329 | correct 1, cap_nothink 1 |
| w3-awqgptq | think_sample | 2 | 0.500 | 0.500 | 0.000 | 1429 / 1429 | 537 (1) | 4.88 | 0.483 | correct 1, cap_open_think 1 |
| w3-awqclip | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 378 / 378 | - (0) | 8.25 | 0.166 | correct 2 |
| w3-awqclip | nothink_sample | 2 | 1.000 | 0.000 | 0.000 | 426 / 426 | - (0) | 7.00 | 0.270 | correct 2 |
| w3-awqclip | think_sample | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | - (0) | 2.88 | 0.680 | cap_open_think 2 |
| w3-ar | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 467 / 467 | - (0) | 10.91 | 0.101 | correct 2 |
| w3-ar | nothink_sample | 2 | 0.500 | 0.000 | 0.000 | 458 / 458 | - (0) | 10.25 | 0.117 | correct 1, wrong_number 1 |
| w3-ar | think_sample | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | - (0) | 4.69 | 0.534 | cap_open_think 2 |
| w2-awqclip | nothink_greedy | 2 | 0.000 | 1.000 | 1.000 | 1024 / 1024 | - (0) | 5.62 | 0.234 | cap_nothink 2 |
| w2-awqclip | nothink_sample | 2 | 0.000 | 1.000 | 0.000 | 1024 / 1024 | - (0) | 5.28 | 0.341 | cap_nothink 2 |
| w2-awqclip | think_sample | 2 | 0.000 | 1.000 | 1.000 | 2048 / 2048 | 0 (1) | 5.88 | 0.260 | cap_open_think 1, cap_after_think 1 |
| w2-ar | nothink_greedy | 2 | 0.000 | 0.500 | 1.000 | 696 / 696 | - (0) | 5.44 | 0.582 | cap_nothink 1, wrong_number 1 |
| w2-ar | nothink_sample | 2 | 0.000 | 0.000 | 0.500 | 196 / 196 | - (0) | 2.91 | 1.464 | no_number 1, wrong_number 1 |
| w2-ar | think_sample | 2 | 0.000 | 0.000 | 0.000 | 2 / 2 | - (0) | 0.56 | 1.988 | stop_open_think 2 |

## Paired (arm - ref; discordant = arm-only / ref-only event)

| endpoint | metric | arm | ref | n | diff | 95% CI | arm-only / ref-only | sign p |
|---|---|---|---|---|---|---|---|---|
| nothink greedy | correct | w3-awqgptq | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | correct | w3-awqclip | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | correct | w3-ar | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | correct | w2-awqclip | w4 | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink greedy | correct | w2-ar | w4 | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink greedy | correct | w3-awqclip | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | correct | w3-ar | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | correct | w2-awqclip | w3-awqgptq | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink greedy | correct | w2-ar | w3-awqgptq | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink greedy | correct | w3-awqgptq | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | correct | w3-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | correct | w3-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | correct | w2-awqclip | bf16 | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink greedy | correct | w2-ar | bf16 | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink greedy | cap | w3-awqgptq | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | cap | w3-awqclip | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | cap | w3-ar | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | cap | w2-awqclip | w4 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink greedy | cap | w2-ar | w4 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink greedy | cap | w3-awqclip | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | cap | w3-ar | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | cap | w2-awqclip | w3-awqgptq | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink greedy | cap | w2-ar | w3-awqgptq | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink greedy | cap | w3-awqgptq | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | cap | w3-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | cap | w3-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | cap | w2-awqclip | bf16 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink greedy | cap | w2-ar | bf16 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink greedy | loop | w3-awqgptq | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w3-awqclip | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w3-ar | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w2-awqclip | w4 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink greedy | loop | w2-ar | w4 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink greedy | loop | w3-awqclip | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w3-ar | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w2-awqclip | w3-awqgptq | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink greedy | loop | w2-ar | w3-awqgptq | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink greedy | loop | w3-awqgptq | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w3-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w3-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink greedy | loop | w2-awqclip | bf16 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink greedy | loop | w2-ar | bf16 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink sample | correct | w3-awqgptq | w4 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | correct | w3-awqclip | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | correct | w3-ar | w4 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | correct | w2-awqclip | w4 | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink sample | correct | w2-ar | w4 | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink sample | correct | w3-awqclip | w3-awqgptq | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink sample | correct | w3-ar | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | correct | w2-awqclip | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | correct | w2-ar | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | correct | w3-awqgptq | bf16 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | correct | w3-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | correct | w3-ar | bf16 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | correct | w2-awqclip | bf16 | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink sample | correct | w2-ar | bf16 | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| nothink sample | cap | w3-awqgptq | w4 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink sample | cap | w3-awqclip | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | cap | w3-ar | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | cap | w2-awqclip | w4 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink sample | cap | w2-ar | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | cap | w3-awqclip | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | cap | w3-ar | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | cap | w2-awqclip | w3-awqgptq | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink sample | cap | w2-ar | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| nothink sample | cap | w3-awqgptq | bf16 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink sample | cap | w3-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | cap | w3-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | cap | w2-awqclip | bf16 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| nothink sample | cap | w2-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w3-awqgptq | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w3-awqclip | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w3-ar | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w2-awqclip | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w2-ar | w4 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink sample | loop | w3-awqclip | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w3-ar | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w2-awqclip | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w2-ar | w3-awqgptq | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| nothink sample | loop | w3-awqgptq | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w3-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w3-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w2-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| nothink sample | loop | w2-ar | bf16 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| think sample | correct | w3-awqgptq | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | correct | w3-awqclip | w4 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | correct | w3-ar | w4 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | correct | w2-awqclip | w4 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | correct | w2-ar | w4 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | correct | w3-awqclip | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | correct | w3-ar | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | correct | w2-awqclip | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | correct | w2-ar | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | correct | w3-awqgptq | bf16 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| think sample | correct | w3-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | correct | w3-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | correct | w2-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | correct | w2-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | cap | w3-awqgptq | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | cap | w3-awqclip | w4 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| think sample | cap | w3-ar | w4 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| think sample | cap | w2-awqclip | w4 | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| think sample | cap | w2-ar | w4 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | cap | w3-awqclip | w3-awqgptq | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| think sample | cap | w3-ar | w3-awqgptq | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| think sample | cap | w2-awqclip | w3-awqgptq | 2 | +0.500 | [+0.000, +1.000] | 1 / 0 | 1 |
| think sample | cap | w2-ar | w3-awqgptq | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | cap | w3-awqgptq | bf16 | 2 | -0.500 | [-1.000, +0.000] | 0 / 1 | 1 |
| think sample | cap | w3-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | cap | w3-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | cap | w2-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | cap | w2-ar | bf16 | 2 | -1.000 | [-1.000, -1.000] | 0 / 2 | 0.5 |
| think sample | loop | w3-awqgptq | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w3-awqclip | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w3-ar | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w2-awqclip | w4 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| think sample | loop | w2-ar | w4 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w3-awqclip | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w3-ar | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w2-awqclip | w3-awqgptq | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| think sample | loop | w2-ar | w3-awqgptq | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w3-awqgptq | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w3-awqclip | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w3-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |
| think sample | loop | w2-awqclip | bf16 | 2 | +1.000 | [+1.000, +1.000] | 2 / 0 | 0.5 |
| think sample | loop | w2-ar | bf16 | 2 | +0.000 | [+0.000, +0.000] | 0 / 0 | 1 |

## Weights (packed-equivalent: b-bit codes + fp16 scale + fp16 zero per group; everything else BF16)

| set | GiB | linears GiB | quantization wall s | rel output error mean / median | rel Frobenius | NLL wikitext |
|---|---|---|---|---|---|---|
| bf16 | 7.834 | 6.641 | None | - / - | - | 2.1028 |
| w4 | 2.957 | 1.764 | 334.4 | 0.0038 / 0.0035 | 0.1237 | 2.1073 |
| w3-awqgptq | 2.542 | 1.349 | 339.5 | 0.0177 / 0.0166 | 0.2646 | 2.2636 |
| w3-awqclip | 2.542 | 1.349 | 403.6 | 0.0223 / 0.0218 | 0.1990 | 2.2854 |
| w3-ar | 2.542 | 1.349 | 1337.1 | 0.0277 / 0.0290 | 0.2098 | 2.2358 |
| w2-awqclip | 2.127 | 0.934 | 404.0 | 0.0922 / 0.0896 | 0.3910 | 3.3683 |
| w2-ar | 2.127 | 0.934 | 1331.6 | 0.1378 / 0.1390 | 0.4609 | 2.8335 |

## Relative output error, mean over layers, per linear type

| set | linear_attn.in_proj_qkv | linear_attn.in_proj_z | linear_attn.out_proj | mlp.down_proj | mlp.gate_proj | mlp.up_proj | self_attn.k_proj | self_attn.o_proj | self_attn.q_proj | self_attn.v_proj |
|---|---|---|---|---|---|---|---|---|---|---|
| w4-awqgptq(E-0068) | 0.0021 | 0.0012 | 0.0070 | 0.0056 | 0.0021 | 0.0050 | 0.0029 | 0.0049 | 0.0009 | 0.0036 |
| w3-awqgptq(E-0068) | 0.0099 | 0.0056 | 0.0320 | 0.0266 | 0.0100 | 0.0237 | 0.0138 | 0.0228 | 0.0043 | 0.0170 |
| w3-awqclip | 0.0138 | 0.0090 | 0.0336 | 0.0318 | 0.0130 | 0.0273 | 0.0236 | 0.0461 | 0.0070 | 0.0233 |
| w2-awqclip | 0.0592 | 0.0419 | 0.1338 | 0.1263 | 0.0565 | 0.1110 | 0.0992 | 0.1972 | 0.0360 | 0.0925 |
| w3-ar | 0.0210 | 0.0107 | 0.0444 | 0.0377 | 0.0135 | 0.0319 | 0.0339 | 0.0595 | 0.0115 | 0.0279 |
| w2-ar | 0.1183 | 0.0533 | 0.2284 | 0.1652 | 0.0657 | 0.1456 | 0.1764 | 0.3371 | 0.0951 | 0.1300 |

problems: none
