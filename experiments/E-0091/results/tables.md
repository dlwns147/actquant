## Per model x cell x arm x split

| model | cell | arm | split | n | score | finish | tok mean | tok med | cell-specific | failure types |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | A | fp16 | pilot | 8 | 0.500 | 0.875 | 1796 | 1680 | P 0.442 R 0.627 R1st 0.625 R2nd 0.629 | {'perfect': 1, 'wrong_rows': 6, 'capped': 1} |
| dense | A | fp16 | main | 16 | 0.417 | 0.875 | 1917 | 1935 | P 0.405 R 0.481 R1st 0.491 R2nd 0.472 | {'wrong_rows': 12, 'extra_rows': 1, 'perfect': 1, 'capped_loop': 2} |
| dense | A | w4kv4 | pilot | 8 | 0.387 | 0.500 | 2287 | 2487 | P 0.393 R 0.518 R1st 0.549 R2nd 0.486 | {'perfect': 1, 'wrong_rows': 3, 'capped_loop': 4} |
| dense | A | w4kv4 | main | 16 | 0.401 | 0.875 | 2046 | 1952 | P 0.390 R 0.486 R1st 0.511 R2nd 0.461 | {'wrong_rows': 14, 'capped_loop': 1, 'capped': 1} |
| dense | A | w4kv2 | pilot | 8 | 0.142 | 0.375 | 2373 | 3072 | P 0.229 R 0.202 R1st 0.246 R2nd 0.157 | {'wrong_rows': 3, 'capped_loop': 5} |
| dense | A | w4kv2 | main | 16 | 0.167 | 0.312 | 2555 | 3072 | P 0.240 R 0.176 R1st 0.182 R2nd 0.170 | {'wrong_rows': 5, 'capped_loop': 9, 'capped': 2} |
| dense | A | knap5.155 | pilot | 8 | 0.264 | 0.500 | 2218 | 2602 | P 0.304 R 0.285 R1st 0.329 R2nd 0.239 | {'wrong_rows': 3, 'perfect': 1, 'capped_loop': 3, 'capped': 1} |
| dense | A | knap5.155 | main | 16 | 0.166 | 0.688 | 1773 | 1936 | P 0.245 R 0.164 R1st 0.190 R2nd 0.138 | {'wrong_rows': 11, 'capped_loop': 4, 'capped': 1} |
| dense | A | grid5.155 | pilot | 8 | 0.297 | 0.500 | 2190 | 2581 | P 0.308 R 0.294 R1st 0.313 R2nd 0.274 | {'wrong_rows': 3, 'perfect': 1, 'capped_loop': 4} |
| dense | A | grid5.155 | main | 16 | 0.211 | 0.750 | 1909 | 2003 | P 0.213 R 0.233 R1st 0.212 R2nd 0.255 | {'wrong_rows': 12, 'capped_loop': 3, 'capped': 1} |
| dense | B | fp16 | pilot | 8 | 0.250 | 0.500 | 7464 | 7709 | partial 0.257 len/gold med 1.02 {'correct_trace': 2, 'correct_no_trace': 0, 'wrong_finished': 2, 'capped': 4} gold>cap 0 | {'wrong_trace': 2, 'correct_trace': 2, 'capped': 4} |
| dense | B | fp16 | main | 72 | 0.472 | 0.556 | 7519 | 8966 | partial 0.489 len/gold med 1.02 {'correct_trace': 34, 'correct_no_trace': 0, 'wrong_finished': 6, 'capped': 32} gold>cap 3 | {'correct_trace': 34, 'wrong_trace': 6, 'capped_loop': 4, 'capped': 28} |
| dense | B | w4kv4 | pilot | 8 | 0.500 | 0.625 | 7965 | 8352 | partial 0.507 len/gold med 1.04 {'correct_trace': 4, 'correct_no_trace': 0, 'wrong_finished': 1, 'capped': 3} gold>cap 0 | {'correct_trace': 4, 'wrong_trace': 1, 'capped': 2, 'capped_loop': 1} |
| dense | B | w4kv4 | main | 72 | 0.333 | 0.375 | 7870 | 9216 | partial 0.381 len/gold med 1.09 {'correct_trace': 24, 'correct_no_trace': 0, 'wrong_finished': 3, 'capped': 45} gold>cap 3 | {'wrong_trace': 3, 'correct_trace': 24, 'capped': 40, 'capped_loop': 5} |
| dense | B | w4kv2 | pilot | 8 | 0.000 | 0.125 | 8319 | 9216 | partial 0.013 len/gold med 1.17 {'correct_trace': 0, 'correct_no_trace': 0, 'wrong_finished': 1, 'capped': 7} gold>cap 0 | {'wrong_trace': 1, 'capped': 6, 'capped_loop': 1} |
| dense | B | w4kv2 | main | 72 | 0.056 | 0.208 | 8186 | 9216 | partial 0.096 len/gold med 1.15 {'correct_trace': 4, 'correct_no_trace': 0, 'wrong_finished': 11, 'capped': 57} gold>cap 3 | {'wrong_trace': 11, 'correct_trace': 4, 'capped': 42, 'capped_loop': 15} |
| dense | B | knap5.155 | pilot | 8 | 0.000 | 1.000 | 40 | 38 | partial 0.000 len/gold med 0.01 {'correct_trace': 0, 'correct_no_trace': 0, 'wrong_finished': 8, 'capped': 0} gold>cap 0 | {'wrong_no_trace': 8} |
| dense | B | knap5.155 | main | 72 | 0.000 | 0.958 | 421 | 39 | partial 0.000 len/gold med 0.01 {'correct_trace': 0, 'correct_no_trace': 0, 'wrong_finished': 69, 'capped': 3} gold>cap 3 | {'wrong_no_trace': 69, 'capped_loop': 3} |
| dense | B | grid5.155 | pilot | 8 | 0.000 | 0.000 | 9216 | 9216 | partial 0.000 len/gold med 1.17 {'correct_trace': 0, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 8} gold>cap 0 | {'capped': 6, 'capped_loop': 2} |
| dense | B | grid5.155 | main | 72 | 0.014 | 0.042 | 8921 | 9216 | partial 0.014 len/gold med 1.20 {'correct_trace': 1, 'correct_no_trace': 0, 'wrong_finished': 2, 'capped': 69} gold>cap 3 | {'wrong_trace': 2, 'correct_trace': 1, 'capped': 63, 'capped_loop': 6} |
| hybrid | A | fp | pilot | 8 | 0.436 | 0.875 | 1950 | 1872 | P 0.423 R 0.481 R1st 0.524 R2nd 0.438 | {'wrong_rows': 7, 'capped_loop': 1} |
| hybrid | A | fp | main | 12 | 0.407 | 0.917 | 1933 | 1969 | P 0.391 R 0.435 R1st 0.434 R2nd 0.435 | {'wrong_rows': 8, 'missing_rows': 1, 'parse_fail': 2, 'capped': 1} |
| hybrid | A | w4kv4 | pilot | 8 | 0.417 | 0.875 | 1891 | 1916 | P 0.390 R 0.508 R1st 0.520 R2nd 0.495 | {'wrong_rows': 7, 'capped_loop': 1} |
| hybrid | A | w4kv4 | main | 12 | 0.362 | 0.917 | 1716 | 1832 | P 0.362 R 0.366 R1st 0.389 R2nd 0.342 | {'wrong_rows': 9, 'missing_rows': 2, 'capped': 1} |
| hybrid | A | w4kv2pace | pilot | 8 | 0.183 | 0.750 | 2247 | 2019 | P 0.164 R 0.264 R1st 0.298 R2nd 0.229 | {'wrong_rows': 4, 'parse_fail': 1, 'missing_rows': 1, 'capped': 1, 'capped_loop': 1} |
| hybrid | A | w4kv2pace | main | 12 | 0.284 | 0.583 | 2481 | 2534 | P 0.261 R 0.324 R1st 0.368 R2nd 0.279 | {'wrong_rows': 7, 'capped_loop': 3, 'capped': 2} |
| hybrid | B | fp | pilot | 8 | 0.625 | 0.625 | 7167 | 8290 | partial 0.625 len/gold med 1.09 {'correct_trace': 5, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 3} gold>cap 0 | {'correct_trace': 5, 'capped_loop': 1, 'capped': 2} |
| hybrid | B | fp | main | 72 | 0.514 | 0.486 | 6425 | 9216 | partial 0.514 len/gold med 0.97 {'correct_trace': 34, 'correct_no_trace': 1, 'wrong_finished': 0, 'capped': 37} gold>cap 9 | {'correct_trace': 34, 'correct_no_trace': 1, 'capped_loop': 14, 'capped': 21, 'capped_solved': 2} |
| hybrid | B | w4kv4 | pilot | 8 | 0.000 | 0.000 | 9216 | 9216 | partial 0.007 len/gold med 1.14 {'correct_trace': 0, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 8} gold>cap 0 | {'capped': 4, 'capped_loop': 4} |
| hybrid | B | w4kv4 | main | 72 | 0.264 | 0.347 | 8009 | 9216 | partial 0.300 len/gold med 1.10 {'correct_trace': 19, 'correct_no_trace': 0, 'wrong_finished': 6, 'capped': 47} gold>cap 9 | {'unsafe_solution_text': 4, 'correct_trace': 19, 'wrong_trace': 2, 'capped': 27, 'capped_loop': 20} |
| hybrid | B | w4kv2pace | pilot | 8 | 0.250 | 0.125 | 8799 | 9216 | partial 0.250 len/gold med 1.14 {'correct_trace': 1, 'correct_no_trace': 0, 'wrong_finished': 0, 'capped': 7} gold>cap 0 | {'correct_trace': 1, 'capped': 3, 'capped_loop': 3, 'capped_loop_solved': 1} |
| hybrid | B | w4kv2pace | main | 72 | 0.181 | 0.208 | 8314 | 9216 | partial 0.181 len/gold med 1.11 {'correct_trace': 9, 'correct_no_trace': 1, 'wrong_finished': 5, 'capped': 57} gold>cap 9 | {'correct_trace': 9, 'unsafe_solution_text': 5, 'capped': 27, 'capped_loop': 27, 'capped_solved': 3, 'correct_no_trace': 1} |

## Paired FP - arm (main split only; 95% bootstrap: cell A by website, cell B by item)

| model | cell | arm | n | clusters | FP score | arm score | gap | 95% | FP finish | arm finish | finish gap | 95% | median tokens arm/FP (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | A | w4kv4 | 16 | 12 | 0.417 | 0.401 | +0.015 | [-0.084, 0.113] | 0.875 | 0.875 | +0.000 | [-0.200, 0.188] | NA |
| dense | A | w4kv2 | 16 | 12 | 0.417 | 0.167 | +0.249 | [0.138, 0.396] | 0.875 | 0.312 | +0.562 | [0.231, 0.824] | NA |
| dense | A | knap5.155 | 16 | 12 | 0.417 | 0.166 | +0.250 | [0.117, 0.439] | 0.875 | 0.688 | +0.188 | [-0.067, 0.467] | NA |
| dense | A | grid5.155 | 16 | 12 | 0.417 | 0.211 | +0.205 | [0.076, 0.377] | 0.875 | 0.750 | +0.125 | [-0.118, 0.400] | NA |

Ordering dense cell A (main, by score): fp16 0.417 > w4kv4 0.401 > grid5.155 0.211 > w4kv2 0.167 > knap5.155 0.166

| dense | B | w4kv4 | 72 | 72 | 0.472 | 0.333 | +0.139 | [0.000, 0.264] | 0.556 | 0.375 | +0.181 | [0.056, 0.306] | 1.000 |
| dense | B | w4kv2 | 72 | 72 | 0.472 | 0.056 | +0.417 | [0.306, 0.542] | 0.556 | 0.208 | +0.347 | [0.194, 0.500] | 1.000 |
| dense | B | knap5.155 | 72 | 72 | 0.472 | 0.000 | +0.472 | [0.361, 0.583] | 0.556 | 0.958 | -0.403 | [-0.528, -0.264] | 0.004 |
| dense | B | grid5.155 | 72 | 72 | 0.472 | 0.014 | +0.458 | [0.347, 0.569] | 0.556 | 0.042 | +0.514 | [0.403, 0.625] | 1.006 |

Ordering dense cell B (main, by score): fp16 0.472 > w4kv4 0.333 > w4kv2 0.056 > grid5.155 0.014 > knap5.155 0.000

| hybrid | A | w4kv4 | 12 | 6 | 0.407 | 0.362 | +0.044 | [-0.200, 0.254] | 0.917 | 0.917 | +0.000 | [0.000, 0.000] | NA |
| hybrid | A | w4kv2pace | 12 | 6 | 0.407 | 0.284 | +0.122 | [-0.034, 0.317] | 0.917 | 0.583 | +0.333 | [0.071, 0.636] | NA |

Ordering hybrid cell A (main, by score): fp 0.407 > w4kv4 0.362 > w4kv2pace 0.284

| hybrid | B | w4kv4 | 72 | 72 | 0.514 | 0.264 | +0.250 | [0.083, 0.403] | 0.486 | 0.347 | +0.139 | [-0.028, 0.292] | 1.000 |
| hybrid | B | w4kv2pace | 72 | 72 | 0.514 | 0.181 | +0.333 | [0.208, 0.458] | 0.486 | 0.208 | +0.278 | [0.153, 0.403] | 1.000 |

Ordering hybrid cell B (main, by score): fp 0.514 > w4kv4 0.264 > w4kv2pace 0.181


## Largest-loss examples (2 per model x cell x arm, main split: FP score - arm score, then longer output)

- **dense A w4kv4** `A|W54_2k_1_filtered` FP 0.523 (wrong_rows, 2335 tok, first margin 5.0) vs arm 0.075 (wrong_rows, 1698 tok, first margin 1.25, mean margin 18.25, tokens with margin<1: 17)
  - FP tail: `' police say\t U.S.\tCNN\t2\nSee why people are flocking to see body of nun 4 years after her burial\t News\tCNN\t1.83\nBody of escaped inmate and convicted killer believed found in Ohio River\t U.S.\tCBS News\t2'`
  - arm tail: `'NN\t2\nSee why people are flocking to see body of nun 4 years after her burial\tEntertainment\tCNN\t183\nBody of escaped inmate and convicted killer believed found in Ohio River\tEntertainment\tCBS News\t2\n```'`
- **dense A w4kv4** `A|W309_2k_2_filtered` FP 0.850 (extra_rows, 781 tok, first margin 4.75) vs arm 0.506 (capped_loop, 3072 tok, first margin 4.25, mean margin 17.41, tokens with margin<1: 1)
  - FP tail: `'Dollar ($) USD\nVirgin Islands of the United States\tUnited States – Dollar ($) USD\nYemen\tUnited States – Dollar ($) USD\nZambia\tUnited States – Dollar ($) USD\nZimbabwe\tUnited States – Dollar ($) USD\n```'`
  - arm tail: `'D\nPuerto Rico\tUnited States – Dollar ($) USD\nQatar\tUnited States – Dollar ($) USD\nPhilippines\tUnited States – Dollar ($) USD\nPakistan\tUnited States – Dollar ($) USD\nPalestinian Authority\tUnited States'`
- **dense A w4kv2** `A|W252_2k_2` FP 0.980 (wrong_rows, 1835 tok, first margin 1.0) vs arm 0.102 (capped_loop, 3072 tok, first margin 5.25, mean margin 14.48, tokens with margin<1: 8)
  - FP tail: `'hesaning  )\n$63/mo - 2009 Chevrolet Malibu LT 1LT 1 LT 1-LT - Easy Financing!\t$3,971\t(1445 S Main St, Chelsea, MI 48118  )\n2009 Ford Focus\t$2,950\t(ANN ARBOR  )\nJeep Patriot 07\t$2,000\t(Ann Arbor  )\n```'`
  - arm tail: `' AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD!'`
- **dense A w4kv2** `A|W309_2k_2_filtered` FP 0.850 (extra_rows, 781 tok, first margin 4.75) vs arm 0.241 (capped_loop, 3072 tok, first margin 4.25, mean margin 16.61, tokens with margin<1: 2)
  - FP tail: `'Dollar ($) USD\nVirgin Islands of the United States\tUnited States – Dollar ($) USD\nYemen\tUnited States – Dollar ($) USD\nZambia\tUnited States – Dollar ($) USD\nZimbabwe\tUnited States – Dollar ($) USD\n```'`
  - arm tail: `'ed States – Dollar ($) USD\nMauritius\tUnited States – Dollar ($) USD\nMauritius\tUnited States – Dollar ($) USD\nMauritius\tUnited States – Dollar ($) USD\nMauritius\tUnited States – Dollar ($) USD\nMauritius'`
- **dense A knap5.155** `A|W133_2k_1` FP 1.000 (perfect, 1977 tok, first margin 6.75) vs arm 0.000 (capped_loop, 3072 tok, first margin 4.25, mean margin 17.31, tokens with margin<1: 0)
  - FP tail: `'le Blvd\t9725 Charleville Blvd, Beverly Hills, CA 90212\t$3,995 - $4,195\t2 Beds\t(424) 842-1129\t2 Wks. Ago\n8960 Cynthia St\t8960 Cynthia St, West Hollywood, CA 90069\t$3,750\t1 Bed\t(424) 424-5727\t2 Wks. Ago'`
  - arm tail: `'y Hills, CA 90212\t$2,795 - $3,195\t1 Bed\t(818) 714-7946\n9925 Robbins Dr\t9925 Robbins Dr, Beverly Hills, CA 90212\t$2,795 - $3,195\t1 Bed\t(818) 714-7946\n9925 Robbins Dr\t9925 Robbins Dr, Beverly Hills, CA '`
- **dense A knap5.155** `A|W252_2k_2` FP 0.980 (wrong_rows, 1835 tok, first margin 1.0) vs arm 0.182 (capped_loop, 3072 tok, first margin 1.62, mean margin 14.03, tokens with margin<1: 1)
  - FP tail: `'hesaning  )\n$63/mo - 2009 Chevrolet Malibu LT 1LT 1 LT 1-LT - Easy Financing!\t$3,971\t(1445 S Main St, Chelsea, MI 48118  )\n2009 Ford Focus\t$2,950\t(ANN ARBOR  )\nJeep Patriot 07\t$2,000\t(Ann Arbor  )\n```'`
  - arm tail: `' - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD! - 4-WD!'`
- **dense A grid5.155** `A|W133_2k_1` FP 1.000 (perfect, 1977 tok, first margin 6.75) vs arm 0.000 (capped_loop, 3072 tok, first margin 6.5, mean margin 16.31, tokens with margin<1: 1)
  - FP tail: `'le Blvd\t9725 Charleville Blvd, Beverly Hills, CA 90212\t$3,995 - $4,195\t2 Beds\t(424) 842-1129\t2 Wks. Ago\n8960 Cynthia St\t8960 Cynthia St, West Hollywood, CA 90069\t$3,750\t1 Bed\t(424) 424-5727\t2 Wks. Ago'`
  - arm tail: `'ls, CA 90211\t$2,900 - $3,599\t2 Beds\t(657) 314-0763\n320 N La Peer Dr\t320 N La Peer Dr, Beverly Hills, CA 90211\t$2,900 - $3,599\t2 Beds\t(657) 314-0763\n320 N La Peer Dr\t320 N La Peer Dr, Beverly Hills, CA'`
- **dense A grid5.155** `A|W54_2k_1_filtered` FP 0.523 (wrong_rows, 2335 tok, first margin 5.0) vs arm 0.000 (capped_loop, 3072 tok, first margin 13.25, mean margin 15.37, tokens with margin<1: 14)
  - FP tail: `' police say\t U.S.\tCNN\t2\nSee why people are flocking to see body of nun 4 years after her burial\t News\tCNN\t1.83\nBody of escaped inmate and convicted killer believed found in Ohio River\t U.S.\tCBS News\t2'`
  - arm tail: `'are flocking to see body of nun 4 years after her burial\tNews\tCNN\t183\nBody of escaped inmate and convicted killer believed found in Ohio River\tU.S.\tCBS News\t506\nSee why people are flocking to see body'`
- **dense B w4kv4** `B|51` FP 1.000 (correct_trace, 4883 tok, first margin 4.88) vs arm 0.000 (capped, 9216 tok, first margin 6.5, mean margin 18.24, tokens with margin<1: 6)
  - FP tail: `'ack the solution:\nFinal step: 4 * 3 = 12\nThe step before: 35 - 31 = 4\nThe first step: 44 - 41 = 3\n\nOutput the solution in the required format:\n<Solution>\n44 - 41 = 3\n35 - 31 = 4\n4 * 3 = 12\n</Solution>'`
  - arm tail: `'drop this branch.\n     |- Try 25 / 44 = 0.57. 0.57 is a decimal, drop this branch.\n    |- Try 66 * 41 = 2706. 2706 exceeds the maximum intermediate result, drop this branch.\n    |- Try 66 / 41 = 1.61.'`
- **dense B w4kv4** `B|161` FP 1.000 (correct_trace, 8916 tok, first margin 4.62) vs arm 0.000 (capped, 9216 tok, first margin 7.12, mean margin 17.08, tokens with margin<1: 18)
  - FP tail: `'k the solution:\nFinal step: 11 + 9 = 20\nThe step before: 33 / 3 = 11\nThe first step: 38 - 29 = 9\n\nOutput the solution in the required format:\n<Solution>\n38 - 29 = 9\n33 / 3 = 11\n11 + 9 = 20\n</Solution>'`
  - arm tail: `'e 158 != 20, drop this branch.\n    |- Try 120 - 38 = 82. Evaluate 82 != 20, drop this branch.\n    |- Try 120 * 38 = 4560. 4560 exceeds the maximum intermediate result, drop this branch.\n    |- Try 120'`
- **dense B w4kv2** `B|183` FP 1.000 (correct_trace, 1360 tok, first margin 4.12) vs arm 0.000 (capped, 9216 tok, first margin 6.5, mean margin 14.84, tokens with margin<1: 29)
  - FP tail: `"!\n\nNow we have found the target, let's trace back the solution:\nFinal step: 2 + 47 = 49\nThe step before: 10 / 5 = 2\nThe first step: 7 + 3 = 10\n\n<Solution>\n7 + 3 = 10\n10 / 5 = 2\n2 + 47 = 49\n</Solution>"`
  - arm tail: `'- Try 5 + 3 = 8. Add 8 to the number set. Current number set: [8, 54], target: 49, just two numbers left.\n    |- Try 54 + 8 = 62. Evaluate 62 != 49, drop this branch.\n    |- Try 54 - 8 = 46. Evaluate '`
- **dense B w4kv2** `B|174` FP 1.000 (correct_trace, 3585 tok, first margin 4.12) vs arm 0.000 (capped, 9216 tok, first margin 6.5, mean margin 13.50, tokens with margin<1: 24)
  - FP tail: `" target, let's trace back the solution:  \nFinal step: 75 - 49 = 26  \nThe step before: 88 - 13 = 75  \nThe first step: 22 * 4 = 88  \n\n<Solution>  \n22 * 4 = 88  \n88 - 13 = 75  \n75 - 49 = 26  \n</Solution>"`
  - arm tail: `' + 22 = 123. Evaluate 123 != 26, drop this branch.\n     |- Try 101 - 22 = 79. Evaluate 79 != 26, drop this branch.\n     |- Try 101 * 22 = 2222. Evaluate 2222 != 26, drop this branch.\n     |- Try 101 /'`
- **dense B knap5.155** `B|59` FP 1.000 (correct_trace, 4087 tok, first margin 4.38) vs arm 0.000 (capped_loop, 9216 tok, first margin 8.12, mean margin 13.18, tokens with margin<1: 8)
  - FP tail: `'nal step: 15 - 1 = 14  \nThe step before: 48 - 33 = 15  \nThe first step: 12 / 12 = 1  \n\nOutput the solution in the required format:  \n<Solution>  \n12 / 12 = 1  \n48 - 33 = 15  \n15 - 1 = 14  \n</Solution>'`
  - arm tail: `' \n33 - 48 = -15 (invalid, discard this branch)  \n33 + 48 = 81  \n33 - 48 = -15 (invalid, discard this branch)  \n33 + 48 = 81  \n33 - 48 = -15 (invalid, discard this branch)  \n33 + 48 = 81  \n33 - 48 = -1'`
- **dense B knap5.155** `B|175` FP 1.000 (correct_trace, 8696 tok, first margin 4.88) vs arm 0.000 (capped_loop, 9216 tok, first margin 7.12, mean margin 14.25, tokens with margin<1: 10)
  - FP tail: `'the solution:\nFinal step: 15 + 26 = 41\nThe step before: 3 * 5 = 15\nThe first step: 49 - 23 = 26\n\nOutput the solution in the required format:\n<Solution>\n49 - 23 = 26\n3 * 5 = 15\n15 + 26 = 41\n</Solution>'`
  - arm tail: `'1  \n51 - 23 = 28  \n28 + 5 = 33  \n33 + 3 = 36  \n36 + 23 = 59  \n59 - 5 = 54  \n54 - 3 = 51  \n51 - 23 = 28  \n28 + 5 = 33  \n33 + 3 = 36  \n36 + 23 = 59  \n59 - 5 = 54  \n54 - 3 = 51  \n51 - 23 = 28  \n28 + 5 = '`
- **dense B grid5.155** `B|127` FP 1.000 (correct_trace, 7018 tok, first margin 4.62) vs arm 0.000 (capped, 9216 tok, first margin 1.38, mean margin 15.03, tokens with margin<1: 12)
  - FP tail: `'k the solution:\nFinal step: 64 - 37 = 27\nThe step before: 8 * 8 = 64\nThe first step: 26 - 18 = 8\n\nOutput the solution in the required format:\n<Solution>\n26 - 18 = 8\n8 * 8 = 64\n64 - 37 = 27\n</Solution>'`
  - arm tail: `'ry 55 * 26 = 1430. Add 1430 to the number set. Current number set: [1430, 8], target: 27, just two numbers left.\n       |- Try 1430 + 8 = 1438. Evaluate 1438 != 27, drop this branch.\n       |- Try 143'`
- **dense B grid5.155** `B|35` FP 1.000 (correct_trace, 5971 tok, first margin 3.5) vs arm 0.000 (capped, 9216 tok, first margin 1.62, mean margin 14.82, tokens with margin<1: 16)
  - FP tail: `'the solution:\nFinal step: 21 + 11 = 32\nThe step before: 25 - 4 = 21\nThe first step: 44 / 11 = 4\n\nOutput the solution in the required format:\n<Solution>\n44 / 11 = 4\n25 - 4 = 21\n21 + 11 = 32\n</Solution>'`
  - arm tail: `'1 = 125. Evaluate 125 != 32, drop this branch.\n    |- Try 55 / 25 = 2.2. 2.2 is a decimal, drop this branch.\n   |- Pick two numbers (44, 25) (numbers left: [11]). Try possible operations.\n    |- Try 2'`
- **hybrid A w4kv4** `A|W8_2k_2_filtered` FP 0.597 (wrong_rows, 1709 tok, first margin 1.38) vs arm 0.000 (wrong_rows, 1232 tok, first margin 1.12, mean margin 10.55, tokens with margin<1: 17)
  - FP tail: `"00\t13 okt. '21\tOleg\nAankoop kapotte iPhones, iPads Samsug aan de hoogste prijs!\tZie omschrijving\t3 jul. '19\teko iPhonefixed\nApple iPad Mini Wi-Fi 32GB Wit\t€ 120,98\t3 jul. '19\tComputerwinkelSpijkenisse"`
  - arm tail: `"\t€ 650,00\tokt. '21\tOleg\nAankoop kapotte iPhones, iPads Samsug aan de hoogste prijs!\tZie omschrijving\tokt. '21\teko iPhonefixed\nApple iPad Mini Wi-Fi 32GB Wit\t€ 120,98\tokt. '21\tComputerwinkelSpijkenisse"`
- **hybrid A w4kv4** `A|W276_2k_1` FP 0.727 (wrong_rows, 1952 tok, first margin 3.38) vs arm 0.185 (wrong_rows, 1939 tok, first margin 0.62, mean margin 12.79, tokens with margin<1: 7)
  - FP tail: `'\t$100\tYES\n000090-0000\tHAHN MARY A, LONG CLAUDIA, LONG KYLE\t19702 HIAWATHA RD, ODESSA\t8/24/2021\t$100\tYES\n000091-0000\tSCHLUNTZ ROY A, SCHLUNTZ NATALIE M\t19734 HIAWATHA RD, ODESSA\t10/15/1999\t$190,000\tYES'`
  - arm tail: `'000\t$100\tYES\n000090-0000\tHAHN MARY A\tLONG CLAUDIA\tLONG KYLE\t19702 HIAWATHA RD, ODESSA\t8/24/2021\t$100\tYES\n000091-0000\tSCHLUNTZ ROY A\tSCHLUNTZ NATALIE M\t19734 HIAWATHA RD, ODESSA\t10/15/1999\t$190,000\tYES'`
- **hybrid A w4kv2pace** `A|W80_2k_1_filtered` FP 0.967 (missing_rows, 713 tok, first margin 1.25) vs arm 0.000 (capped_loop, 3072 tok, first margin 1.12, mean margin 9.37, tokens with margin<1: 42)
  - FP tail: `'8GB, Handy\t€ 1.079,00\nSamsung Galaxy S20 FE 5G 128GB, Handy\t€ 634,00\nSamsung Galaxy A32 5G 128GB, Handy\t€ 306,00\nSamsung Galaxy S20 FE 5G 128GB, Handy\t€ 634,00\nSamsung Galaxy A51 128GB, Handy\t€ 343,00'`
  - arm tail: `', Handy\t€ 821,00\nSamsung\tGalaxy S21 5G 128GB, Handy\t€ 821,00\nSamsung\tGalaxy S21 5G 128GB, Handy\t€ 821,00\nSamsung\tGalaxy S21 5G 128GB, Handy\t€ 821,00\nSamsung\tGalaxy S21 5G 128GB, Handy\t€ 821,00\nSamsung'`
- **hybrid A w4kv2pace** `A|W276_2k_1` FP 0.727 (wrong_rows, 1952 tok, first margin 3.38) vs arm 0.182 (wrong_rows, 1987 tok, first margin 0.38, mean margin 10.51, tokens with margin<1: 6)
  - FP tail: `'\t$100\tYES\n000090-0000\tHAHN MARY A, LONG CLAUDIA, LONG KYLE\t19702 HIAWATHA RD, ODESSA\t8/24/2021\t$100\tYES\n000091-0000\tSCHLUNTZ ROY A, SCHLUNTZ NATALIE M\t19734 HIAWATHA RD, ODESSA\t10/15/1999\t$190,000\tYES'`
  - arm tail: `'\n000090-0000\tHAHN MARY A<br/>LONG CLAUDIA<br/>LONG KYLE\t19702 HIAWATHA RD, ODESSA\t8/24/2021\t$100\tYES\n000091-0000\tSCHLUNTZ ROY A<br/>SCHLUNTZ NATALIE M\t19734 HIAWATHA RD, ODESSA\t10/15/1999\t$190,000\tYES'`
- **hybrid B w4kv4** `B|153` FP 1.000 (correct_trace, 2191 tok, first margin 0.62) vs arm 0.000 (capped, 9216 tok, first margin 0.12, mean margin 8.79, tokens with margin<1: 687)
  - FP tail: `'36\n36 - 7 = 29\n\nExample 2:\n16 * 9 = 144\n18 - 6 = 12\n144 / 12 = 12\n\nMy derived solution:\n45 / 15 = 3\n6 - 3 = 3\n3 * 16 = 48\n\nThis looks correct.\n\n<Solution>\n45 / 15 = 3\n6 - 3 = 3\n3 * 16 = 48\n</Solution>'`
  - arm tail: `'ep: 45 / 15 = 3\n\nOutput the solution in the required format:\n<Solution>\n45 / 15 = 3\n6 - 3 = 3\n16 * 3 = 48\n</Solution>\n```\n\nWait, the prompt says "Output the solution in the required format: <Solution>'`
- **hybrid B w4kv4** `B|194` FP 1.000 (correct_trace, 1169 tok, first margin 0.88) vs arm 0.000 (capped, 9216 tok, first margin 0.12, mean margin 12.55, tokens with margin<1: 12)
  - FP tail: `' 30$.\n      - Evaluate 30 == 30. Target found!\n\nTrace back:\nFinal step: $6 * 5 = 30$\nPrevious step: $21 - 15 = 6$\nFirst step: $40 - 19 = 21$\n\n<Solution>\n40 - 19 = 21\n21 - 15 = 6\n6 * 5 = 30\n</Solution>'`
  - arm tail: `'p this branch.\n     |- Try 760 * 75 = 57000. 57000 exceeds the maximum intermediate result, drop this branch.\n     |- Try 760 / 75 = 10.13. 10.13 is a decimal, drop this branch.\n    |- Try 40 / 19 = 2'`
- **hybrid B w4kv2pace** `B|153` FP 1.000 (correct_trace, 2191 tok, first margin 0.62) vs arm 0.000 (capped, 9216 tok, first margin 2.25, mean margin 11.11, tokens with margin<1: 200)
  - FP tail: `'36\n36 - 7 = 29\n\nExample 2:\n16 * 9 = 144\n18 - 6 = 12\n144 / 12 = 12\n\nMy derived solution:\n45 / 15 = 3\n6 - 3 = 3\n3 * 16 = 48\n\nThis looks correct.\n\n<Solution>\n45 / 15 = 3\n6 - 3 = 3\n3 * 16 = 48\n</Solution>'`
  - arm tail: `"y $16 / 5$. No.\n\nLet's try **45** and **16** -> $45 - 16 = 29$.\nSet: [29, 15, 6].\nPick (29, 15). Try $29 - 15 = 14$. Set: [14, 6]. No.\nPick (29, 15). Try $29 + 15 = 44$. No.\nPick (29, 15). Try $29 * 1"`
- **hybrid B w4kv2pace** `B|194` FP 1.000 (correct_trace, 1169 tok, first margin 0.88) vs arm 0.000 (capped_loop, 9216 tok, first margin 1.12, mean margin 9.70, tokens with margin<1: 344)
  - FP tail: `' 30$.\n      - Evaluate 30 == 30. Target found!\n\nTrace back:\nFinal step: $6 * 5 = 30$\nPrevious step: $21 - 15 = 6$\nFirst step: $40 - 19 = 21$\n\n<Solution>\n40 - 19 = 21\n21 - 15 = 6\n6 * 5 = 30\n</Solution>'`
  - arm tail: `' 4 = 36.\n$15 + 19 = 34. $40 - 34 = 6.\n$40 + 15 = 55. $55 - 19 = 36.\n$40 + 19 = 59. $59 - 15 = 44.\n$40 - 15 = 25. $25 + 19 = 44.\n$40 - 19 = 21. $21 + 15 = 36.\n$15 - 19 no.\n$19 - 15 = 4. $40 - 4 = 36.\n$'`
