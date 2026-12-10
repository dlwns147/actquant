## Dense table with knap5.155 / grid5.155 (Qwen3-8B, greedy; knap/grid: engine93sp3, uniform: engine93 fp16 / engine93s packed)

| cell | arm | split | n | score | cap/unfinished | mean gen tok | median tok | peak GiB (max_memory_allocated) | KV B/token measured | KV B/token kvlayout | weight+KV memory_bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| html_to_tsv 2k (A) | fp16 | all | 24 | 0.444 | 0.125 | 1876 | 1918 | timing:50.7 / rest:69.3 | n/a (not recorded) | n/a | n/a |
| html_to_tsv 2k (A) | fp16 | main | 16 | 0.417 | 0.125 | 1917 | 1935 |  | | |  |
| html_to_tsv 2k (A) | fp16 | pilot | 8 | 0.500 | 0.125 | 1796 | 1680 |  | | |  |
| html_to_tsv 2k (A) | w4kv4 | all | 24 | 0.397 | 0.250 | 2126 | 1952 | timing:29.1 / rest:65.7 | n/a (not recorded) | n/a | n/a |
| html_to_tsv 2k (A) | w4kv4 | main | 16 | 0.401 | 0.125 | 2046 | 1952 |  | | |  |
| html_to_tsv 2k (A) | w4kv4 | pilot | 8 | 0.387 | 0.500 | 2287 | 2487 |  | | |  |
| html_to_tsv 2k (A) | w4kv2 | all | 24 | 0.159 | 0.667 | 2494 | 3072 | timing:25.4 / rest:43.3 | n/a (not recorded) | n/a | n/a |
| html_to_tsv 2k (A) | w4kv2 | main | 16 | 0.167 | 0.688 | 2555 | 3072 |  | | |  |
| html_to_tsv 2k (A) | w4kv2 | pilot | 8 | 0.142 | 0.625 | 2373 | 3072 |  | | |  |
| html_to_tsv 2k (A) | knap5.155 | all | 24 | 0.199 | 0.375 | 1921 | 2086 | 44.5 | 19596 | 19596 | 5.535e+09 |
| html_to_tsv 2k (A) | knap5.155 | main | 16 | 0.166 | 0.312 | 1773 | 1936 |  | | |  |
| html_to_tsv 2k (A) | knap5.155 | pilot | 8 | 0.264 | 0.500 | 2218 | 2602 |  | | |  |
| html_to_tsv 2k (A) | grid5.155 | all | 24 | 0.240 | 0.333 | 2003 | 2011 | 45.4 | 20732 | 20732 | 5.533e+09 |
| html_to_tsv 2k (A) | grid5.155 | main | 16 | 0.211 | 0.250 | 1909 | 2003 |  | | |  |
| html_to_tsv 2k (A) | grid5.155 | pilot | 8 | 0.297 | 0.500 | 2190 | 2581 |  | | |  |
| countdown 8k (B) | fp16 | all | 80 | 0.450 | 0.450 | 7514 | 8966 | timing:34.3 / rest:64.8 | n/a (not recorded) | n/a | n/a |
| countdown 8k (B) | fp16 | main | 72 | 0.472 | 0.444 | 7519 | 8966 |  | | |  |
| countdown 8k (B) | fp16 | pilot | 8 | 0.250 | 0.500 | 7464 | 7709 |  | | |  |
| countdown 8k (B) | w4kv4 | all | 80 | 0.350 | 0.600 | 7880 | 9216 | timing:21.8 / rest:67.9 | n/a (not recorded) | n/a | n/a |
| countdown 8k (B) | w4kv4 | main | 72 | 0.333 | 0.625 | 7870 | 9216 |  | | |  |
| countdown 8k (B) | w4kv4 | pilot | 8 | 0.500 | 0.375 | 7965 | 8352 |  | | |  |
| countdown 8k (B) | w4kv2 | all | 80 | 0.050 | 0.800 | 8199 | 9216 | timing:19.6 / rest:75.5 | n/a (not recorded) | n/a | n/a |
| countdown 8k (B) | w4kv2 | main | 72 | 0.056 | 0.792 | 8186 | 9216 |  | | |  |
| countdown 8k (B) | w4kv2 | pilot | 8 | 0.000 | 0.875 | 8319 | 9216 |  | | |  |
| countdown 8k (B) | knap5.155 | all | 80 | 0.000 | 0.037 | 383 | 39 | 42.2 | 19596 | 19596 | 5.535e+09 |
| countdown 8k (B) | knap5.155 | main | 72 | 0.000 | 0.042 | 421 | 39 |  | | |  |
| countdown 8k (B) | knap5.155 | pilot | 8 | 0.000 | 0.000 | 40 | 38 |  | | |  |
| countdown 8k (B) | grid5.155 | all | 80 | 0.013 | 0.963 | 8951 | 9216 | 43.2 | 20732 | 20732 | 5.533e+09 |
| countdown 8k (B) | grid5.155 | main | 72 | 0.014 | 0.958 | 8921 | 9216 |  | | |  |
| countdown 8k (B) | grid5.155 | pilot | 8 | 0.000 | 1.000 | 9216 | 9216 |  | | |  |

## Paired differences (main split; 95% bootstrap, cell A clustered by website, cell B by item). Positive = first arm higher

| cell | contrast | n | clusters | mean diff score | 95% | diff finish rate | 95% |
|---|---|---|---|---|---|---|---|
| html_to_tsv 2k (A) | fp16 - w4kv4 | 16 | 12 | +0.015 | [-0.084, +0.113] | +0.000 | [-0.200, +0.188] |
| html_to_tsv 2k (A) | fp16 - w4kv2 | 16 | 12 | +0.249 | [+0.138, +0.396] | +0.562 | [+0.231, +0.824] |
| html_to_tsv 2k (A) | fp16 - knap5.155 | 16 | 12 | +0.250 | [+0.117, +0.439] | +0.188 | [-0.067, +0.467] |
| html_to_tsv 2k (A) | fp16 - grid5.155 | 16 | 12 | +0.205 | [+0.076, +0.377] | +0.125 | [-0.118, +0.400] |
| html_to_tsv 2k (A) | knap5.155 - w4kv4 | 16 | 12 | -0.235 | [-0.424, -0.082] | -0.188 | [-0.467, +0.067] |
| html_to_tsv 2k (A) | knap5.155 - w4kv2 | 16 | 12 | -0.001 | [-0.150, +0.126] | +0.375 | [+0.067, +0.611] |
| html_to_tsv 2k (A) | grid5.155 - w4kv4 | 16 | 12 | -0.190 | [-0.379, -0.039] | -0.125 | [-0.400, +0.118] |
| html_to_tsv 2k (A) | grid5.155 - w4kv2 | 16 | 12 | +0.044 | [-0.111, +0.181] | +0.438 | [+0.071, +0.706] |
| html_to_tsv 2k (A) | knap5.155 - grid5.155 | 16 | 12 | -0.045 | [-0.102, -0.001] | -0.062 | [-0.267, +0.154] |
| countdown 8k (B) | fp16 - w4kv4 | 72 | 72 | +0.139 | [+0.014, +0.264] | +0.181 | [+0.056, +0.306] |
| countdown 8k (B) | fp16 - w4kv2 | 72 | 72 | +0.417 | [+0.292, +0.528] | +0.347 | [+0.194, +0.500] |
| countdown 8k (B) | fp16 - knap5.155 | 72 | 72 | +0.472 | [+0.361, +0.583] | -0.403 | [-0.528, -0.278] |
| countdown 8k (B) | fp16 - grid5.155 | 72 | 72 | +0.458 | [+0.347, +0.583] | +0.514 | [+0.403, +0.625] |
| countdown 8k (B) | knap5.155 - w4kv4 | 72 | 72 | -0.333 | [-0.444, -0.222] | +0.583 | [+0.444, +0.708] |
| countdown 8k (B) | knap5.155 - w4kv2 | 72 | 72 | -0.056 | [-0.111, -0.014] | +0.750 | [+0.653, +0.847] |
| countdown 8k (B) | grid5.155 - w4kv4 | 72 | 72 | -0.319 | [-0.431, -0.222] | -0.333 | [-0.444, -0.222] |
| countdown 8k (B) | grid5.155 - w4kv2 | 72 | 72 | -0.042 | [-0.097, +0.014] | -0.167 | [-0.278, -0.069] |
| countdown 8k (B) | knap5.155 - grid5.155 | 72 | 72 | -0.014 | [-0.042, +0.000] | +0.917 | [+0.847, +0.972] |

Ordering (main, by score): cell A: fp16 0.417 > w4kv4 0.401 > grid5.155 0.211 > w4kv2 0.167 > knap5.155 0.166; cell B: fp16 0.472 > w4kv4 0.333 > w4kv2 0.056 > grid5.155 0.014 > knap5.155 0.000

## Failure split by cell, arm and output-length bin (all items, pilot + main). types = finalize5 failure types

### html_to_tsv 2k (A)

| arm | length bin (gen tok) | n | mean score | capped | failure types |
|---|---|---|---|---|---|
| fp16 | 0-1024 | 3 | 0.700 | 0 | {'wrong_rows': 1, 'perfect': 1, 'extra_rows': 1} |
| fp16 | 1024-2048 | 14 | 0.456 | 0 | {'perfect': 1, 'wrong_rows': 13} |
| fp16 | 2048-4096 | 7 | 0.312 | 3 | {'capped_loop': 2, 'wrong_rows': 4, 'capped': 1} |
| w4kv4 | 0-1024 | 1 | 1.000 | 0 | {'perfect': 1} |
| w4kv4 | 1024-2048 | 15 | 0.475 | 0 | {'wrong_rows': 15} |
| w4kv4 | 2048-4096 | 8 | 0.175 | 6 | {'capped': 1, 'wrong_rows': 2, 'capped_loop': 5} |
| w4kv2 | 0-1024 | 3 | 0.109 | 0 | {'wrong_rows': 3} |
| w4kv2 | 1024-2048 | 4 | 0.353 | 0 | {'wrong_rows': 4} |
| w4kv2 | 2048-4096 | 17 | 0.122 | 16 | {'capped_loop': 14, 'wrong_rows': 1, 'capped': 2} |
| knap5.155 | 0-1024 | 8 | 0.340 | 0 | {'wrong_rows': 7, 'perfect': 1} |
| knap5.155 | 1024-2048 | 4 | 0.350 | 0 | {'wrong_rows': 4} |
| knap5.155 | 2048-4096 | 12 | 0.055 | 9 | {'capped_loop': 7, 'capped': 2, 'wrong_rows': 3} |
| grid5.155 | 0-1024 | 6 | 0.482 | 0 | {'wrong_rows': 5, 'perfect': 1} |
| grid5.155 | 1024-2048 | 7 | 0.378 | 0 | {'wrong_rows': 7} |
| grid5.155 | 2048-4096 | 11 | 0.020 | 8 | {'capped_loop': 7, 'capped': 1, 'wrong_rows': 3} |

### countdown 8k (B)

| arm | length bin (gen tok) | n | mean score | capped | failure types |
|---|---|---|---|---|---|
| fp16 | 1024-2048 | 2 | 1.000 | 0 | {'correct_trace': 2} |
| fp16 | 2048-4096 | 5 | 0.800 | 0 | {'correct_trace': 4, 'wrong_trace': 1} |
| fp16 | 4096-8192 | 29 | 0.793 | 0 | {'wrong_trace': 6, 'correct_trace': 23} |
| fp16 | 8192-inf | 44 | 0.159 | 36 | {'capped': 32, 'capped_loop': 4, 'wrong_trace': 1, 'correct_trace': 7} |
| w4kv4 | 0-1024 | 2 | 0.000 | 0 | {'wrong_trace': 2} |
| w4kv4 | 1024-2048 | 1 | 1.000 | 0 | {'correct_trace': 1} |
| w4kv4 | 2048-4096 | 3 | 1.000 | 0 | {'correct_trace': 3} |
| w4kv4 | 4096-8192 | 22 | 0.909 | 0 | {'wrong_trace': 2, 'correct_trace': 20} |
| w4kv4 | 8192-inf | 52 | 0.077 | 48 | {'capped': 42, 'correct_trace': 4, 'capped_loop': 6} |
| w4kv2 | 0-1024 | 1 | 0.000 | 0 | {'wrong_trace': 1} |
| w4kv2 | 1024-2048 | 2 | 0.000 | 0 | {'wrong_trace': 2} |
| w4kv2 | 2048-4096 | 5 | 0.400 | 0 | {'correct_trace': 2, 'wrong_trace': 3} |
| w4kv2 | 4096-8192 | 7 | 0.286 | 0 | {'wrong_trace': 5, 'correct_trace': 2} |
| w4kv2 | 8192-inf | 65 | 0.000 | 64 | {'capped_loop': 16, 'capped': 48, 'wrong_trace': 1} |
| knap5.155 | 0-1024 | 77 | 0.000 | 0 | {'wrong_no_trace': 77} |
| knap5.155 | 8192-inf | 3 | 0.000 | 3 | {'capped_loop': 3} |
| grid5.155 | 0-1024 | 1 | 0.000 | 0 | {'wrong_trace': 1} |
| grid5.155 | 2048-4096 | 2 | 0.500 | 0 | {'correct_trace': 1, 'wrong_trace': 1} |
| grid5.155 | 8192-inf | 77 | 0.000 | 77 | {'capped': 69, 'capped_loop': 8} |

### Failure-type totals per cell and arm (all items)

| cell | arm | types | n_nan_logit rows |
|---|---|---|---|
| A | fp16 | {'wrong_rows': 18, 'perfect': 2, 'capped_loop': 2, 'extra_rows': 1, 'capped': 1} | 0 |
| A | w4kv4 | {'wrong_rows': 17, 'capped': 1, 'capped_loop': 5, 'perfect': 1} | 0 |
| A | w4kv2 | {'capped_loop': 14, 'wrong_rows': 8, 'capped': 2} | 0 |
| A | knap5.155 | {'wrong_rows': 14, 'capped_loop': 7, 'capped': 2, 'perfect': 1} | 0 |
| A | grid5.155 | {'capped_loop': 7, 'capped': 1, 'wrong_rows': 15, 'perfect': 1} | 0 |
| B | fp16 | {'wrong_trace': 8, 'capped': 32, 'correct_trace': 36, 'capped_loop': 4} | 0 |
| B | w4kv4 | {'capped': 42, 'correct_trace': 28, 'wrong_trace': 4, 'capped_loop': 6} | 0 |
| B | w4kv2 | {'capped_loop': 16, 'capped': 48, 'wrong_trace': 12, 'correct_trace': 4} | 0 |
| B | knap5.155 | {'wrong_no_trace': 77, 'capped_loop': 3} | 0 |
| B | grid5.155 | {'capped': 69, 'capped_loop': 8, 'correct_trace': 1, 'wrong_trace': 2} | 0 |

## Examples where arms disagree: 3 per arm (knap5.155, grid5.155), vs fp16 (all items; 2 largest FP-minus-arm losses, 1 largest arm-better win; per cell shown for the cell with most disagreement)

- **knap5.155 loss** cell A `A|W133_2k_1`: fp16 1.000 (perfect, 1977 tok, first margin 6.75) vs knap5.155 0.000 (capped_loop, 3072 tok, first margin 4.25, mean margin 17.31, margin<1 tokens 0)
  - fp16 tail: `'ills, CA 90212\t$3,995 - $4,195\t2 Beds\t(424) 842-1129\t2 Wks. Ago\n8960 Cynthia St\t8960 Cynthia St, West Hollywood, CA 90069\t$3,750\t1 Bed\t(424) 424-5727\t2 Wks. Ago'`
  - knap5.155 tail: `'(818) 714-7946\n9925 Robbins Dr\t9925 Robbins Dr, Beverly Hills, CA 90212\t$2,795 - $3,195\t1 Bed\t(818) 714-7946\n9925 Robbins Dr\t9925 Robbins Dr, Beverly Hills, CA '`
- **knap5.155 best arm-vs-fp16 (win or smallest loss)** cell A `A|W189_2k_2_filtered`: fp16 0.000 (capped_loop, 3072 tok, first margin 3.25) vs knap5.155 0.000 (capped, 3072 tok, first margin 9.75, mean margin 20.55, margin<1 tokens 4)
  - fp16 tail: `'\t(717) 745-5545\nAll Points Home Inspections Services\tBlakely\t(570) 280-5370\nHomechek, Inc\tYork\t(717) 965-6535\nChestnut Property Inspections, LLC\tRichland\t(717) '`
  - knap5.155 tail: `'nell\tClearview Inspections LLC\t(570) 561-3981\nDonald Minehart, CMI\tThe Diamond Group Home Inspections\t(412) 342-6663\nDean Osborn\tTEK Services Group, LLC\t(717) 3'`
- **knap5.155 loss** cell B `B|97`: fp16 1.000 (correct_trace, 6008 tok, first margin 3.88) vs knap5.155 0.000 (wrong_no_trace, 37 tok, first margin 8.75, mean margin 16.27, margin<1 tokens 0)
  - fp16 tail: `'\nThe step before: 36 - 30 = 6\nThe first step: 34 - 29 = 5\n\nOutput the solution in the required format:\n<Solution>\n34 - 29 = 5\n36 - 30 = 6\n6 * 5 = 30\n</Solution>'`
  - knap5.155 tail: `'<Solution>\n36 - 34 = 2  \n29 + 2 = 31  \n31 - 30 = 1  \n</Solution>'`
- **knap5.155 loss** cell B `B|90`: fp16 1.000 (correct_trace, 6181 tok, first margin 4.62) vs knap5.155 0.000 (wrong_no_trace, 40 tok, first margin 7.88, mean margin 20.60, margin<1 tokens 0)
  - fp16 tail: `':  \nFinal step: 5 * 10 = 50  \nThe step before: 27 - 22 = 5  \nThe first step: 45 - 18 = 27  \n\n<Solution>  \n45 - 18 = 27  \n27 - 22 = 5  \n5 * 10 = 50  \n</Solution>'`
  - knap5.155 tail: `'<Solution>\n10 + 22 = 32  \n45 - 18 = 27  \n32 + 27 = 59  \n</Solution>'`
- **grid5.155 loss** cell A `A|W133_2k_1`: fp16 1.000 (perfect, 1977 tok, first margin 6.75) vs grid5.155 0.000 (capped_loop, 3072 tok, first margin 6.5, mean margin 16.31, margin<1 tokens 1)
  - fp16 tail: `'ills, CA 90212\t$3,995 - $4,195\t2 Beds\t(424) 842-1129\t2 Wks. Ago\n8960 Cynthia St\t8960 Cynthia St, West Hollywood, CA 90069\t$3,750\t1 Bed\t(424) 424-5727\t2 Wks. Ago'`
  - grid5.155 tail: `') 314-0763\n320 N La Peer Dr\t320 N La Peer Dr, Beverly Hills, CA 90211\t$2,900 - $3,599\t2 Beds\t(657) 314-0763\n320 N La Peer Dr\t320 N La Peer Dr, Beverly Hills, CA'`
- **grid5.155 best arm-vs-fp16 (win or smallest loss)** cell A `A|W7_2k_1`: fp16 0.754 (wrong_rows, 2026 tok, first margin 4.75) vs grid5.155 0.885 (wrong_rows, 1783 tok, first margin 11.75, mean margin 16.14, margin<1 tokens 7)
  - fp16 tail: `'ers (2022 breach)\tEmail addresses\nThe Kodi Foundation\tEmail addresses\nGenesis Market\tEmail addresses\nSundry Files\tEmail addresses\nLeaked Reality\tEmail addresses'`
  - grid5.155 tail: `'IP addresses, Passwords, Usernames\nGawker\tEmail addresses, Passwords, Usernames\nWeee\tDelivery instructions, Email addresses, Names, Phone numbers, Purchases\n```'`
- **grid5.155 loss** cell B `B|97`: fp16 1.000 (correct_trace, 6008 tok, first margin 3.88) vs grid5.155 0.000 (capped, 9216 tok, first margin 0.38, mean margin 14.75, margin<1 tokens 7)
  - fp16 tail: `'\nThe step before: 36 - 30 = 6\nThe first step: 34 - 29 = 5\n\nOutput the solution in the required format:\n<Solution>\n34 - 29 = 5\n36 - 30 = 6\n6 * 5 = 30\n</Solution>'`
  - grid5.155 tail: `'      |- Try 95 * 34 = 3230. 3230 exceeds the maximum intermediate result, drop this branch.\n       |- Try 95 / 34 = 2.79. 2.79 is a decimal, drop this branch.\n'`
- **grid5.155 loss** cell B `B|90`: fp16 1.000 (correct_trace, 6181 tok, first margin 4.62) vs grid5.155 0.000 (wrong_trace, 607 tok, first margin 2.0, mean margin 18.23, margin<1 tokens 9)
  - fp16 tail: `':  \nFinal step: 5 * 10 = 50  \nThe step before: 27 - 22 = 5  \nThe first step: 45 - 18 = 27  \n\n<Solution>  \n45 - 18 = 27  \n27 - 22 = 5  \n5 * 10 = 50  \n</Solution>'`
  - grid5.155 tail: `'nal step: 28 + 22 = 50\n     |- Step before: 18 + 10 = 28\n     |- First step: 18 + 10 = 28\n\n</Search Procedure>\n\n<Solution>\n18 + 10 = 28\n28 + 22 = 50\n</Solution>'`
