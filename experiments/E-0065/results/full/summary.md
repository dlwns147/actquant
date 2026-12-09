| arm_decoder | n | acc | gap vs kv16 [95% CI] | FP✓arm✗ / FP✗arm✓ | cap | loop | mean tok | tok/s | ftypes |
|---|---|---|---|---|---|---|---|---|---|
| fp_inject_greedy | 100 | 0.15 | +0.04 [-0.04, +0.12] | 11 / 7 | 0.83 | 0.30 | 3635 | 973 | cap_open_think 53, cap_open_think+loop 30, correct 15, wrong_number 2 |
| kv16_greedy | 100 | 0.19 | — | — | 0.79 | 0.32 | 3546 | 1111 | cap_open_think 47, cap_open_think+loop 32, correct 19, wrong_number 2 |
| kv16_sampled | 100 | 0.18 | — | — | 0.82 | 0.00 | 3678 | 1099 | cap_after_think 1, cap_open_think 81, correct 18 |
| kv2_exact_greedy | 100 | 0.08 | +0.11 [+0.02, +0.20] | 16 / 5 | 0.91 | 0.51 | 3842 | 947 | cap_open_think 40, cap_open_think+loop 51, correct 8, wrong_number 1 |
| kv2_greedy | 100 | 0.07 | +0.12 [+0.04, +0.21] | 16 / 4 | 0.92 | 0.56 | 3877 | 1214 | cap_open_think 36, cap_open_think+loop 56, correct 7, wrong_number 1 |
| kv2_sampled | 100 | 0.06 | +0.12 [+0.04, +0.20] | 15 / 3 | 0.94 | 0.03 | 3967 | 1078 | cap_open_think 91, cap_open_think+loop 3, correct 6 |
| kv2_taylor_greedy | 100 | 0.06 | +0.13 [+0.04, +0.21] | 17 / 4 | 0.93 | 0.52 | 3889 | 1039 | cap_open_think 41, cap_open_think+loop 52, correct 6, wrong_number 1 |
| kv3_greedy | 100 | 0.13 | +0.06 [-0.02, +0.14] | 12 / 6 | 0.86 | 0.31 | 3709 | 1160 | cap_after_think 1, cap_open_think 54, cap_open_think+loop 31, correct 13, wrong_number 1 |
| kv3_sampled | 100 | 0.20 | -0.02 [-0.11, +0.07] | 10 / 12 | 0.80 | 0.00 | 3606 | 977 | cap_after_think 1, cap_open_think 79, correct 20 |
| rot2_greedy | 100 | 0.02 | +0.17 [+0.09, +0.25] | 19 / 2 | 0.98 | 0.67 | 4054 | 1323 | cap_open_think 31, cap_open_think+loop 67, correct 2 |
