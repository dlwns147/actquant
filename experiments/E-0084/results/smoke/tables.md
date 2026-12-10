# E-0084 tables (finalize84.py; facts only)

## Per arm and endpoint

| arm | KV bits (mean) | KV KiB/token @4K / 16K / 128K | endpoint | n | acc | cap rate | loop rate | tokens mean | median top1-top2 margin | mean entropy | frac steps margin<0.5 | failure types |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a2 | 4 | 10.172 / 10.043 / 10.005 | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 474 | 13.00 | 0.130 | 0.024 | {'correct': 2} |
| a2 | 4 | 10.172 / 10.043 / 10.005 | nothink_sample | 2 | 1.000 | 0.000 | 0.000 | 487 | 12.88 | 0.114 | 0.033 | {'correct': 2} |
| a2 | 4 | 10.172 / 10.043 / 10.005 | think_sample | 2 | 0.500 | 0.500 | 0.000 | 1952 | 9.88 | 0.375 | 0.076 | {'correct': 1, 'cap_open_think': 1} |
| a3 | 2 | 6.203 / 6.051 / 6.006 | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 357 | 12.38 | 0.098 | 0.026 | {'correct': 2} |
| a3 | 2 | 6.203 / 6.051 / 6.006 | nothink_sample | 2 | 1.000 | 0.000 | 0.000 | 458 | 12.75 | 0.094 | 0.023 | {'correct': 2} |
| a3 | 2 | 6.203 / 6.051 / 6.006 | think_sample | 2 | 0.000 | 1.000 | 0.000 | 2048 | 7.38 | 0.490 | 0.100 | {'cap_open_think': 2} |
| a2k3 | 3 | 8.188 / 8.047 / 8.006 | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 462 | 13.00 | 0.136 | 0.031 | {'correct': 2} |
| a2k3 | 3 | 8.188 / 8.047 / 8.006 | nothink_sample | 2 | 1.000 | 0.000 | 0.000 | 538 | 11.88 | 0.173 | 0.034 | {'correct': 2} |
| a2k3 | 3 | 8.188 / 8.047 / 8.006 | think_sample | 2 | 0.000 | 1.000 | 0.000 | 2048 | 8.12 | 0.449 | 0.086 | {'cap_after_think': 1, 'cap_open_think': 1} |
| a2mix | 2.5 | 7.195 / 7.049 / 7.006 | nothink_greedy | 2 | 1.000 | 0.000 | 0.000 | 400 | 12.75 | 0.098 | 0.023 | {'correct': 2} |
| a2mix | 2.5 | 7.195 / 7.049 / 7.006 | nothink_sample | 2 | 1.000 | 0.000 | 0.000 | 450 | 13.00 | 0.110 | 0.035 | {'correct': 2} |
| a2mix | 2.5 | 7.195 / 7.049 / 7.006 | think_sample | 2 | 0.000 | 1.000 | 0.000 | 2048 | 6.25 | 0.507 | 0.095 | {'cap_open_think': 2} |

## Paired differences (arm - reference), shared items, bootstrap 95% CI (2000, seed 0), exact sign-test p

| metric | arm | ref | n | arm mean | ref mean | diff | CI95 | arm-only | ref-only | sign p |
|---|---|---|---|---|---|---|---|---|---|---|
| gsm_nothink_greedy_correct | a2k3 | a2 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_nothink_greedy_correct | a2k3 | a3 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_nothink_greedy_correct | a2mix | a2 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_nothink_greedy_correct | a2mix | a3 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_nothink_greedy_correct | a2k3 | a2mix | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_nothink_sample_correct | a2k3 | a2 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_nothink_sample_correct | a2k3 | a3 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_nothink_sample_correct | a2mix | a2 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_nothink_sample_correct | a2mix | a3 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_nothink_sample_correct | a2k3 | a2mix | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_think_sample_correct | a2k3 | a2 | 2 | 0.000 | 0.500 | -0.500 | [-1.000, +0.000] | 0 | 1 | 1 |
| gsm_think_sample_correct | a2k3 | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_think_sample_correct | a2mix | a2 | 2 | 0.000 | 0.500 | -0.500 | [-1.000, +0.000] | 0 | 1 | 1 |
| gsm_think_sample_correct | a2mix | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| gsm_think_sample_correct | a2k3 | a2mix | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_greedy | a2k3 | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_greedy | a2k3 | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_greedy | a2mix | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_greedy | a2mix | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_greedy | a2k3 | a2mix | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_sample | a2k3 | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_sample | a2k3 | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_sample | a2mix | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_sample | a2mix | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_cap_sample | a2k3 | a2mix | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_greedy | a2k3 | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_greedy | a2k3 | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_greedy | a2mix | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_greedy | a2mix | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_greedy | a2k3 | a2mix | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2k3 | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2k3 | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2mix | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2mix | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| nothink_loop_sample | a2k3 | a2mix | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_cap | a2k3 | a2 | 2 | 1.000 | 0.500 | +0.500 | [+0.000, +1.000] | 1 | 0 | 1 |
| think_cap | a2k3 | a3 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_cap | a2mix | a2 | 2 | 1.000 | 0.500 | +0.500 | [+0.000, +1.000] | 1 | 0 | 1 |
| think_cap | a2mix | a3 | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_cap | a2k3 | a2mix | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_loop | a2k3 | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_loop | a2k3 | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_loop | a2mix | a2 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_loop | a2mix | a3 | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_loop | a2k3 | a2mix | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_tokens | a2k3 | a2 | 2 | 2048.000 | 1951.500 | +96.500 | [+0.000, +193.000] | 1 | 0 | 1 |
| think_tokens | a2k3 | a3 | 2 | 2048.000 | 2048.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_tokens | a2mix | a2 | 2 | 2048.000 | 1951.500 | +96.500 | [+0.000, +193.000] | 1 | 0 | 1 |
| think_tokens | a2mix | a3 | 2 | 2048.000 | 2048.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |
| think_tokens | a2k3 | a2mix | 2 | 2048.000 | 2048.000 | +0.000 | [+0.000, +0.000] | 0 | 0 | 1 |

## Failure-type counts of the discordant items (correct for one arm only), per endpoint

- think_sample a2k3 vs a2: (cap_after_think | correct): 1
- think_sample a2mix vs a2: (cap_open_think | correct): 1
