## Hybrid FP arm (Qwen3.5-4B, BF16 weights + BF16 KV + FP32 GDN state, hyb93b BF16 engine, greedy, non-thinking)

| cell | split | n | score (official) | capped / unfinished | mean gen tok | median | max | peak GiB |
|---|---|---|---|---|---|---|---|---|
| A | all | 20 | 0.418 | 0.100 | 1940 | 1934 | 3072 | 41.598228931427 |
| A | pilot | 8 | 0.436 | 0.125 | 1950 | 1872 | 3072 |  |
| A | main | 12 | 0.407 | 0.083 | 1933 | 1969 | 3072 |  |
| B | all | 80 | 0.525 | 0.500 | 6500 | 8836 | 9216 | 27.09673023223877 |
| B | pilot | 8 | 0.625 | 0.375 | 7167 | 8290 | 9216 |  |
| B | main | 72 | 0.514 | 0.514 | 6425 | 9216 | 9216 |  |

## Failure types per cell

| cell | type | n | mean score | mean gen tok |
|---|---|---|---|---|
| A | capped | 1 | 0.096 | 3072 |
| A | capped_loop | 1 | 0.232 | 3072 |
| A | missing_rows | 1 | 0.967 | 713 |
| A | parse_fail | 2 | 0.000 | 1942 |
| A | wrong_rows | 15 | 0.471 | 1870 |
| B | capped | 23 | 0.000 | 9216 |
| B | capped_loop | 15 | 0.000 | 9216 |
| B | capped_solved | 2 | 1.000 | 9216 |
| B | correct_no_trace | 1 | 1.000 | 5052 |
| B | correct_trace | 39 | 1.000 | 3751 |

## Cell A by prompt length bin and by website (score)

| bin | n | score |
|---|---|---|
| 16000-18000 | 5 | 0.019 |
| 18000-20000 | 1 | 0.096 |
| 20000-22000 | 7 | 0.649 |
| 22000-24000 | 7 | 0.519 |

## Cell B by generated-token bin (score, capped)

| gen tok bin | n | score | capped |
|---|---|---|---|
| 1024-4096 | 26 | 1.000 | 0.00 |
| 4096-9216 | 14 | 1.000 | 0.00 |
| 9216-1000000000 | 40 | 0.050 | 1.00 |

## Examples (largest / smallest score per cell; first_margin, mean margin, mean entropy)

- A loss A|W233_2k_1_filtered: score 0.000, type wrong_rows, gen 1441/3072, first_margin 2.12, mean margin 13.24, mean ent 0.007; head: `'PPIN\tProperty Name\tParcel Number\tAppraisal Date\tChanged Date\tRendition Date\n17564\tADVANCE AUTO PARTS #101408\t0808M-01-004.007\t3/22/2019\t5/22/2020\t3/23/2020\n2216'` tail: `'020\n7336\tALLEN BEVERAGE\tL\t7/15/1995\t7/11/2019\t3/29/2019\n15727\tALLSTATE INSURANCE CO #70339\tL\t5/4/2020\t5/4/2020\t3/30/2020'`
- A win A|W278_2k_1: score 0.985, type wrong_rows, gen 1915/3072, first_margin 4.5, mean margin 14.71, mean ent 0.002; head: `'cannibalcorpse.com\t2d, 7h\t$24.99\nconvertmp3.io\t9d, 23h\t$124.99\nposta.ca\t8h, 36m\t$40.25\nreunidas.com\t3d, 7h\t$24.99\npolice.mx\t7d, 13h\t$40.99\nvendito.com\t7h, 36m\t$'` tail: `'.99\nsion.io\t8d, 23h\t$124.99\nkczu.net\t1d, 7h\t$24.99\noowb.net\t7h, 35m\t$24.99\nialb.net\t1d, 7h\t$24.99\nefhi.net\t2d, 7h\t$24.99'`
- B loss B|108: score 0.000, type capped_loop, gen 9216/9216, first_margin 1.75, mean margin 12.88, mean ent 0.026; head: `'To solve the problem with numbers [23, 5, 42, 20] and target 23, we follow the specified search procedure.\n\n**Initial number set:** [23, 5, 42, 20], target: 23.'` tail: `'5 = 15$. $42 - 15 = 27$.\n- $42 - 20 = 22$. $22 - 5 = 17$.\n- $42 - 5 = 37$. $37 - 20 = 17$.\n- $20 - 5 = 15$. $42 - 15 = 2'`
- B win B|28: score 1.000, type correct_trace, gen 2356/9216, first_margin 1.62, mean margin 8.76, mean ent 0.205; head: `'To solve the problem with numbers [6, 34, 29, 34] and target 36, we follow the specified search procedure.\n\n**Initial number set:** [6, 34, 29, 34], target: 36.'` tail: `'ution steps:\n    34 / 34 = 1\n    29 + 1 = 30\n    30 + 6 = 36\n\n<Solution>\n34 / 34 = 1\n29 + 1 = 30\n30 + 6 = 36\n</Solution>'`
