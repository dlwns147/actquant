# E-0084 tables (finalize84.py; facts only)

## Per arm and endpoint

| arm | KV bits (mean) | KV KiB/token @4K / 16K / 128K | endpoint | n | acc | cap rate | loop rate | tokens mean | median top1-top2 margin | mean entropy | frac steps margin<0.5 | failure types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a2 | 4 | 10.172 / 10.043 / 10.005 | nothink_greedy | 300 | 0.867 | 0.060 | 0.000 | 425 | 11.00 | 0.146 | 0.031 | {'correct': 260, 'cap_nothink': 18, 'wrong_number': 22} |
| a2 | 4 | 10.172 / 10.043 / 10.005 | nothink_sample | 300 | 0.857 | 0.090 | 0.000 | 456 | 10.75 | 0.161 | 0.034 | {'correct': 257, 'wrong_number': 16, 'cap_nothink': 27} |
| a2 | 4 | 10.172 / 10.043 / 10.005 | think_sample | 300 | 0.803 | 0.173 | 0.027 | 6577 | 5.62 | 0.433 | 0.087 | {'correct': 241, 'cap_open_think': 50, 'cap_after_think': 2, 'wrong_number': 7} |
| a3 | 2 | 6.203 / 6.051 / 6.006 | nothink_greedy | 300 | 0.870 | 0.057 | 0.000 | 431 | 10.25 | 0.155 | 0.032 | {'correct': 261, 'cap_nothink': 17, 'wrong_number': 22} |
| a3 | 2 | 6.203 / 6.051 / 6.006 | nothink_sample | 300 | 0.860 | 0.087 | 0.000 | 461 | 10.12 | 0.174 | 0.036 | {'correct': 258, 'cap_nothink': 26, 'wrong_number': 16} |
| a3 | 2 | 6.203 / 6.051 / 6.006 | think_sample | 300 | 0.690 | 0.293 | 0.033 | 7870 | 4.88 | 0.457 | 0.091 | {'cap_open_think': 85, 'correct': 207, 'cap_after_think': 3, 'wrong_number': 5} |
| a2k3 | 3 | 8.188 / 8.047 / 8.006 | nothink_greedy | 300 | 0.873 | 0.053 | 0.000 | 425 | 10.88 | 0.146 | 0.031 | {'correct': 262, 'cap_nothink': 16, 'wrong_number': 22} |
| a2k3 | 3 | 8.188 / 8.047 / 8.006 | nothink_sample | 300 | 0.850 | 0.077 | 0.000 | 458 | 10.62 | 0.162 | 0.035 | {'correct': 255, 'cap_nothink': 23, 'wrong_number': 22} |
| a2k3 | 3 | 8.188 / 8.047 / 8.006 | think_sample | 300 | 0.840 | 0.130 | 0.013 | 6335 | 5.38 | 0.440 | 0.089 | {'correct': 252, 'cap_open_think': 37, 'wrong_number': 9, 'cap_after_think': 2} |
| a2mix | 2.5 | 7.195 / 7.049 / 7.006 | nothink_greedy | 300 | 0.880 | 0.043 | 0.000 | 416 | 10.62 | 0.147 | 0.032 | {'correct': 264, 'cap_nothink': 13, 'wrong_number': 23} |
| a2mix | 2.5 | 7.195 / 7.049 / 7.006 | nothink_sample | 300 | 0.830 | 0.097 | 0.000 | 465 | 10.38 | 0.170 | 0.036 | {'cap_nothink': 29, 'correct': 249, 'wrong_number': 22} |
| a2mix | 2.5 | 7.195 / 7.049 / 7.006 | think_sample | 300 | 0.763 | 0.213 | 0.020 | 7139 | 5.25 | 0.450 | 0.091 | {'correct': 229, 'cap_after_think': 3, 'cap_open_think': 61, 'wrong_number': 7} |

## Paired differences (arm - reference), shared items, bootstrap 95% CI (2000, seed 0), exact sign-test p

| metric | arm | ref | n | arm mean | ref mean | diff | CI95 | arm-only | ref-only | sign p |
|---|---|---|---|---|---|---|---|---|---|---|
| gsm_nothink_greedy_correct | a2k3 | a2 | 300 | 0.873 | 0.867 | +0.007 | [-0.023, +0.037] | 13 | 11 | 0.839 |
| gsm_nothink_greedy_correct | a2k3 | a3 | 300 | 0.873 | 0.870 | +0.003 | [-0.030, +0.040] | 14 | 13 | 1 |
| gsm_nothink_greedy_correct | a2mix | a2 | 300 | 0.880 | 0.867 | +0.013 | [-0.017, +0.047] | 14 | 10 | 0.541 |
| gsm_nothink_greedy_correct | a2mix | a3 | 300 | 0.880 | 0.870 | +0.010 | [-0.020, +0.040] | 12 | 9 | 0.664 |
| gsm_nothink_greedy_correct | a2k3 | a2mix | 300 | 0.873 | 0.880 | -0.007 | [-0.040, +0.027] | 11 | 13 | 0.839 |
| gsm_nothink_sample_correct | a2k3 | a2 | 300 | 0.850 | 0.857 | -0.007 | [-0.043, +0.030] | 15 | 17 | 0.86 |
| gsm_nothink_sample_correct | a2k3 | a3 | 300 | 0.850 | 0.860 | -0.010 | [-0.043, +0.023] | 11 | 14 | 0.69 |
| gsm_nothink_sample_correct | a2mix | a2 | 300 | 0.830 | 0.857 | -0.027 | [-0.063, +0.010] | 12 | 20 | 0.215 |
| gsm_nothink_sample_correct | a2mix | a3 | 300 | 0.830 | 0.860 | -0.030 | [-0.060, +0.000] | 7 | 16 | 0.0931 |
| gsm_nothink_sample_correct | a2k3 | a2mix | 300 | 0.850 | 0.830 | +0.020 | [-0.017, +0.057] | 19 | 13 | 0.377 |
| gsm_think_sample_correct | a2k3 | a2 | 300 | 0.840 | 0.803 | +0.037 | [+0.000, +0.073] | 22 | 11 | 0.0801 |
| gsm_think_sample_correct | a2k3 | a3 | 300 | 0.840 | 0.690 | +0.150 | [+0.110, +0.197] | 50 | 5 | 2.14e-10 |
| gsm_think_sample_correct | a2mix | a2 | 300 | 0.763 | 0.803 | -0.040 | [-0.083, +0.003] | 17 | 29 | 0.104 |
| gsm_think_sample_correct | a2mix | a3 | 300 | 0.763 | 0.690 | +0.073 | [+0.023, +0.123] | 41 | 19 | 0.00622 |
| gsm_think_sample_correct | a2k3 | a2mix | 300 | 0.840 | 0.763 | +0.077 | [+0.037, +0.120] | 31 | 8 | 0.000294 |
| nothink_cap_greedy | a2k3 | a2 | 300 | 0.053 | 0.060 | -0.007 | [-0.037, +0.023] | 9 | 11 | 0.824 |
| nothink_cap_greedy | a2k3 | a3 | 300 | 0.053 | 0.057 | -0.003 | [-0.033, +0.030] | 11 | 12 | 1 |
| nothink_cap_greedy | a2mix | a2 | 300 | 0.043 | 0.060 | -0.017 | [-0.043, +0.010] | 6 | 11 | 0.332 |
| nothink_cap_greedy | a2mix | a3 | 300 | 0.043 | 0.057 | -0.013 | [-0.043, +0.013] | 8 | 12 | 0.503 |
| nothink_cap_greedy | a2k3 | a2mix | 300 | 0.053 | 0.043 | +0.010 | [-0.017, +0.040] | 10 | 7 | 0.629 |
| nothink_cap_sample | a2k3 | a2 | 300 | 0.077 | 0.090 | -0.013 | [-0.043, +0.017] | 9 | 13 | 0.523 |
| nothink_cap_sample | a2k3 | a3 | 300 | 0.077 | 0.087 | -0.010 | [-0.040, +0.017] | 8 | 11 | 0.648 |
| nothink_cap_sample | a2mix | a2 | 300 | 0.097 | 0.090 | +0.007 | [-0.027, +0.043] | 16 | 14 | 0.856 |
| nothink_cap_sample | a2mix | a3 | 300 | 0.097 | 0.087 | +0.010 | [-0.023, +0.043] | 15 | 12 | 0.701 |
| nothink_cap_sample | a2k3 | a2mix | 300 | 0.077 | 0.097 | -0.020 | [-0.057, +0.013] | 11 | 17 | 0.345 |
| nothink_loop_greedy | a2k3 | a2 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_greedy | a2k3 | a3 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_greedy | a2mix | a2 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_greedy | a2mix | a3 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_greedy | a2k3 | a2mix | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2k3 | a2 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2k3 | a3 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2mix | a2 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2mix | a3 | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2k3 | a2mix | 300 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_cap | a2k3 | a2 | 300 | 0.130 | 0.173 | -0.043 | [-0.083, -0.007] | 12 | 25 | 0.047 |
| think_cap | a2k3 | a3 | 300 | 0.130 | 0.293 | -0.163 | [-0.213, -0.120] | 6 | 55 | 5.38e-11 |
| think_cap | a2mix | a2 | 300 | 0.213 | 0.173 | +0.040 | [-0.003, +0.087] | 32 | 20 | 0.126 |
| think_cap | a2mix | a3 | 300 | 0.213 | 0.293 | -0.080 | [-0.133, -0.030] | 21 | 45 | 0.00427 |
| think_cap | a2k3 | a2mix | 300 | 0.130 | 0.213 | -0.083 | [-0.127, -0.040] | 10 | 35 | 0.000247 |
| think_loop | a2k3 | a2 | 300 | 0.013 | 0.027 | -0.013 | [-0.037, +0.007] | 3 | 7 | 0.344 |
| think_loop | a2k3 | a3 | 300 | 0.013 | 0.033 | -0.020 | [-0.047, +0.003] | 4 | 10 | 0.18 |
| think_loop | a2mix | a2 | 300 | 0.020 | 0.027 | -0.007 | [-0.033, +0.017] | 6 | 8 | 0.791 |
| think_loop | a2mix | a3 | 300 | 0.020 | 0.033 | -0.013 | [-0.040, +0.013] | 6 | 10 | 0.454 |
| think_loop | a2k3 | a2mix | 300 | 0.013 | 0.020 | -0.007 | [-0.027, +0.013] | 4 | 6 | 0.754 |
| think_tokens | a2k3 | a2 | 300 | 6335.263 | 6576.970 | -241.707 | [-814.383, +326.887] | 137 | 136 | 1 |
| think_tokens | a2k3 | a3 | 300 | 6335.263 | 7869.940 | -1534.677 | [-2121.097, -992.157] | 94 | 173 | 1.53e-06 |
| think_tokens | a2mix | a2 | 300 | 7139.360 | 6576.970 | +562.390 | [-75.337, +1171.860] | 160 | 108 | 0.00178 |
| think_tokens | a2mix | a3 | 300 | 7139.360 | 7869.940 | -730.580 | [-1334.683, -112.653] | 115 | 142 | 0.105 |
| think_tokens | a2k3 | a2mix | 300 | 6335.263 | 7139.360 | -804.097 | [-1396.533, -230.387] | 116 | 155 | 0.0208 |

## Failure-type counts of the discordant items (correct for one arm only), per endpoint

- nothink_greedy a2k3 vs a2: (correct | cap_nothink): 9, (cap_nothink | correct): 7, (wrong_number | correct): 4, (correct | wrong_number): 4
- nothink_greedy a2k3 vs a3: (correct | cap_nothink): 9, (cap_nothink | correct): 8, (correct | wrong_number): 5, (wrong_number | correct): 5
- nothink_greedy a2mix vs a2: (correct | cap_nothink): 8, (correct | wrong_number): 6, (cap_nothink | correct): 5, (wrong_number | correct): 5
- nothink_greedy a2mix vs a3: (correct | cap_nothink): 8, (cap_nothink | correct): 5, (correct | wrong_number): 4, (wrong_number | correct): 4
- nothink_greedy a2k3 vs a2mix: (cap_nothink | correct): 8, (correct | cap_nothink): 6, (wrong_number | correct): 5, (correct | wrong_number): 5
- nothink_sample a2k3 vs a2: (wrong_number | correct): 9, (correct | cap_nothink): 9, (cap_nothink | correct): 8, (correct | wrong_number): 6
- nothink_sample a2k3 vs a3: (wrong_number | correct): 8, (correct | cap_nothink): 6, (cap_nothink | correct): 6, (correct | wrong_number): 5
- nothink_sample a2mix vs a2: (cap_nothink | correct): 12, (correct | cap_nothink): 8, (wrong_number | correct): 8, (correct | wrong_number): 4
- nothink_sample a2mix vs a3: (cap_nothink | correct): 10, (correct | cap_nothink): 7, (wrong_number | correct): 6
- nothink_sample a2k3 vs a2mix: (correct | cap_nothink): 13, (wrong_number | correct): 7, (cap_nothink | correct): 6, (correct | wrong_number): 6
- think_sample a2k3 vs a2: (correct | cap_open_think): 22, (cap_open_think | correct): 11
- think_sample a2k3 vs a3: (correct | cap_open_think): 47, (cap_open_think | correct): 5, (correct | cap_after_think): 3
- think_sample a2mix vs a2: (cap_open_think | correct): 27, (correct | cap_open_think): 17, (cap_after_think | correct): 2
- think_sample a2mix vs a3: (correct | cap_open_think): 40, (cap_open_think | correct): 19, (correct | cap_after_think): 1
- think_sample a2k3 vs a2mix: (correct | cap_open_think): 29, (cap_open_think | correct): 8, (correct | cap_after_think): 2
