## Dense uniform rows (Qwen3-8B, engine93 fp16 / engine93s packed, greedy, non-thinking)

| benchmark | arm | split | n | accuracy (official score) | cap / unfinished rate | mean gen tokens | median | peak mem GiB (max_memory_allocated, timing.jsonl) |
|---|---|---|---|---|---|---|---|---|
| html_to_tsv 2k (input 16-24K, gold ~2K) | fp16 | all | 24 | 0.444 | 0.125 | 1876 | 1918 | timing:50.7 / rest:69.3 |
| html_to_tsv 2k (input 16-24K, gold ~2K) | fp16 | main | 16 | 0.417 | 0.125 | 1917 | 1935 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | fp16 | pilot | 8 | 0.500 | 0.125 | 1796 | 1680 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv4 | all | 24 | 0.397 | 0.250 | 2126 | 1952 | timing:29.1 / rest:65.7 |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv4 | main | 16 | 0.401 | 0.125 | 2046 | 1952 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv4 | pilot | 8 | 0.387 | 0.500 | 2287 | 2487 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv2 | all | 24 | 0.159 | 0.667 | 2494 | 3072 | timing:25.4 / rest:43.3 |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv2 | main | 16 | 0.167 | 0.688 | 2555 | 3072 |  |
| html_to_tsv 2k (input 16-24K, gold ~2K) | w4kv2 | pilot | 8 | 0.142 | 0.625 | 2373 | 3072 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | fp16 | all | 80 | 0.450 | 0.450 | 7514 | 8966 | timing:34.3 / rest:64.8 |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | fp16 | main | 72 | 0.472 | 0.444 | 7519 | 8966 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | fp16 | pilot | 8 | 0.250 | 0.500 | 7464 | 7709 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv4 | all | 80 | 0.350 | 0.600 | 7880 | 9216 | timing:21.8 / rest:67.9 |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv4 | main | 72 | 0.333 | 0.625 | 7870 | 9216 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv4 | pilot | 8 | 0.500 | 0.375 | 7965 | 8352 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv2 | all | 80 | 0.050 | 0.800 | 8199 | 9216 | timing:19.6 / rest:75.5 |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv2 | main | 72 | 0.056 | 0.792 | 8186 | 9216 |  |
| countdown 8k (input ~6.5K, gold ~8K; cap 9216) | w4kv2 | pilot | 8 | 0.000 | 0.875 | 8319 | 9216 |  |

Pending (not run; wait for engines / picks): dense knap5.155, grid5.155; all hybrid arms.

## Failure split by task (cell) and output-length bin (all items, pilot + main)

### html_to_tsv 2k (input 16-24K, gold ~2K)

| arm | length bin (gen tokens) | n | mean score | capped | failure types |
|---|---|---|---|---|---|
| fp16 | 0-1024 | 3 | 0.700 | 0 | {'perfect': 1, 'wrong_rows': 1, 'extra_rows': 1} |
| fp16 | 1024-2048 | 14 | 0.456 | 0 | {'wrong_rows': 13, 'perfect': 1} |
| fp16 | 2048-4096 | 7 | 0.312 | 3 | {'wrong_rows': 4, 'capped': 1, 'capped_loop': 2} |
| w4kv4 | 0-1024 | 1 | 1.000 | 0 | {'perfect': 1} |
| w4kv4 | 1024-2048 | 15 | 0.475 | 0 | {'wrong_rows': 15} |
| w4kv4 | 2048-4096 | 8 | 0.175 | 6 | {'capped_loop': 5, 'wrong_rows': 2, 'capped': 1} |
| w4kv2 | 0-1024 | 3 | 0.109 | 0 | {'wrong_rows': 3} |
| w4kv2 | 1024-2048 | 4 | 0.353 | 0 | {'wrong_rows': 4} |
| w4kv2 | 2048-4096 | 17 | 0.122 | 16 | {'capped_loop': 14, 'wrong_rows': 1, 'capped': 2} |

### countdown 8k (input ~6.5K, gold ~8K; cap 9216)

| arm | length bin (gen tokens) | n | mean score | capped | failure types |
|---|---|---|---|---|---|
| fp16 | 1024-2048 | 2 | 1.000 | 0 | {'correct_trace': 2} |
| fp16 | 2048-4096 | 5 | 0.800 | 0 | {'correct_trace': 4, 'wrong_trace': 1} |
| fp16 | 4096-8192 | 29 | 0.793 | 0 | {'wrong_trace': 6, 'correct_trace': 23} |
| fp16 | 8192-inf | 44 | 0.159 | 36 | {'capped': 32, 'correct_trace': 7, 'wrong_trace': 1, 'capped_loop': 4} |
| w4kv4 | 0-1024 | 2 | 0.000 | 0 | {'wrong_trace': 2} |
| w4kv4 | 1024-2048 | 1 | 1.000 | 0 | {'correct_trace': 1} |
| w4kv4 | 2048-4096 | 3 | 1.000 | 0 | {'correct_trace': 3} |
| w4kv4 | 4096-8192 | 22 | 0.909 | 0 | {'correct_trace': 20, 'wrong_trace': 2} |
| w4kv4 | 8192-inf | 52 | 0.077 | 48 | {'correct_trace': 4, 'capped': 42, 'capped_loop': 6} |
| w4kv2 | 0-1024 | 1 | 0.000 | 0 | {'wrong_trace': 1} |
| w4kv2 | 1024-2048 | 2 | 0.000 | 0 | {'wrong_trace': 2} |
| w4kv2 | 2048-4096 | 5 | 0.400 | 0 | {'correct_trace': 2, 'wrong_trace': 3} |
| w4kv2 | 4096-8192 | 7 | 0.286 | 0 | {'wrong_trace': 5, 'correct_trace': 2} |
| w4kv2 | 8192-inf | 65 | 0.000 | 64 | {'capped': 48, 'capped_loop': 16, 'wrong_trace': 1} |

## Per-task (html source page / countdown) is one task per cell; per-item score by arm (main+pilot) where arms disagree: 3 examples per arm

- **w4kv4 cell A loss** `A|W8_2k_2_filtered` fp16 0.527 (wrong_rows, 2280 tok, first margin 3.25) vs w4kv4 0.000 (capped_loop, 3072 tok, first margin 1.75)
  - fp16 tail: `" iPads Samsug aan de hoogste prijs!\tZie omschrijving\t3 jul. '19\teko iPhonefixed\nApple iPad Mini Wi-Fi 32GB Wit\t€\xa0120,98\t3 jul. '19\tComputerwinkelSpijkenisse\n```"`
  - w4kv4 tail: `"erm (Touchscreen + LCD + Onderdelen) AA+ Kwalite\t€\xa018,50\t7 jun. '19\tStuff Enough\niPhone 4 Scherm (Touchscreen + LCD + Onderdelen) AA+ Kwalite\t€\xa018,50\t7 jun. '19"`
- **w4kv4 cell A loss** `A|W54_2k_1_filtered` fp16 0.523 (wrong_rows, 2335 tok, first margin 5.0) vs w4kv4 0.075 (wrong_rows, 1698 tok, first margin 1.25)
  - fp16 tail: `'re flocking to see body of nun 4 years after her burial\t News\tCNN\t1.83\nBody of escaped inmate and convicted killer believed found in Ohio River\t U.S.\tCBS News\t2'`
  - w4kv4 tail: `'body of nun 4 years after her burial\tEntertainment\tCNN\t183\nBody of escaped inmate and convicted killer believed found in Ohio River\tEntertainment\tCBS News\t2\n```'`
- **w4kv4 cell A win/arm better** `A|W278_2k_1_filtered` fp16 0.282 (capped_loop, 3072 tok, first margin 3.5) vs w4kv4 0.783 (wrong_rows, 1835 tok, first margin 0.75)
  - fp16 tail: `', 13h\t$24.99\nforddeals.com\t2d, 7h\t$24.99\ntransys.com\t2d, 7h\t$24.99\ncurp.info\t2d, 23h\t$24.99\nffxi.us\t13h, 34m\t$24.99\nbbb.bio\t1d, 23h\t$24.99\nargos.biz\t2d, 13h\t$24'`
  - w4kv4 tail: `'.io\t23h 35m\t$124.99\npork.io\tdropping\t$124.99\nsion.io\t8d 23h\t$124.99\nkczu.net\t1d 7h\t$24.99\noowb.net\t7h 35m\t$24.99\nialb.net\t1d 7h\t$24.99\nefhi.net\t2d 7h\t$24.99\n```'`
- **w4kv4 cell B loss** `B|97` fp16 1.000 (correct_trace, 6008 tok, first margin 3.88) vs w4kv4 0.000 (capped, 9216 tok, first margin 5.75)
  - fp16 tail: `'\nThe step before: 36 - 30 = 6\nThe first step: 34 - 29 = 5\n\nOutput the solution in the required format:\n<Solution>\n34 - 29 = 5\n36 - 30 = 6\n6 * 5 = 30\n</Solution>'`
  - w4kv4 tail: `' != 30, drop this branch.\n     |- Try 66 / 5 = 13.2. 13.2 is a decimal, drop this branch.\n    |- Try 36 - 30 = 6. Add 6 to the number set. Current number set: ['`
- **w4kv4 cell B loss** `B|90` fp16 1.000 (correct_trace, 6181 tok, first margin 4.62) vs w4kv4 0.000 (wrong_trace, 613 tok, first margin 6.5)
  - fp16 tail: `':  \nFinal step: 5 * 10 = 50  \nThe step before: 27 - 22 = 5  \nThe first step: 45 - 18 = 27  \n\n<Solution>  \n45 - 18 = 27  \n27 - 22 = 5  \n5 * 10 = 50  \n</Solution>'`
  - w4kv4 tail: `'22 = 50\nThe step before: 18 + 10 = 28\nThe first step: 18 + 10 = 28\n\nOutput the solution in the required format:\n<Solution>\n18 + 10 = 28\n28 + 22 = 50\n</Solution>'`
- **w4kv4 cell B win/arm better** `B|142` fp16 0.000 (wrong_trace, 9198 tok, first margin 5.0) vs w4kv4 1.000 (correct_trace, 8424 tok, first margin 7.0)
  - fp16 tail: `' 48 - 16 = 3  \nThe first step: 37 - 21 = 16  \n\nOutput the solution in the required format:  \n<Solution>  \n37 - 21 = 16  \n48 - 16 = 3  \n3 + 25 = 28  \n</Solution>'`
  - w4kv4 tail: `'e step before: 48 / 16 = 3\nThe first step: 37 - 21 = 16\n\nOutput the solution in the required format:\n<Solution>\n37 - 21 = 16\n48 / 16 = 3\n3 + 25 = 28\n</Solution>'`
- **w4kv2 cell A loss** `A|W7_2k_2` fp16 0.901 (wrong_rows, 1908 tok, first margin 6.75) vs w4kv2 0.000 (capped_loop, 3072 tok, first margin 11.25)
  - fp16 tail: `'River City Media Spam List\tEmail addresses, IP addresses, Names, Physical addresses\nWeee\tDelivery instructions, Email addresses, Names, Phone numbers, Purchases'`
  - w4kv2 tail: `'esses, Passwords, Usernames, Dates of birth, Email addresses, IP addresses, Passwords, Usernames, Dates of birth, Email addresses, IP addresses, Passwords, User'`
- **w4kv2 cell A loss** `A|W252_2k_2` fp16 0.980 (wrong_rows, 1835 tok, first margin 1.0) vs w4kv2 0.102 (capped_loop, 3072 tok, first margin 5.25)
  - fp16 tail: `'bu LT 1LT 1 LT 1-LT - Easy Financing!\t$3,971\t(1445 S Main St, Chelsea, MI 48118  )\n2009 Ford Focus\t$2,950\t(ANN ARBOR  )\nJeep Patriot 07\t$2,000\t(Ann Arbor  )\n```'`
  - w4kv2 tail: `' AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD! AWD!'`
- **w4kv2 cell A win/arm better** `A|W80_2k_2_filtered` fp16 0.000 (wrong_rows, 1451 tok, first margin 3.75) vs w4kv2 0.025 (capped_loop, 3072 tok, first margin 0.75)
  - fp16 tail: `'\nSamsung Galaxy A32 5G 64GB, Handy Awesome Black, Android 10, 4 GB\t€ 277,00\nSamsung Galaxy A02s 32GB, Handy White, Dual SIM, Android 10, 3 GB DDR 4\t€ 149,90\n```'`
  - w4kv2 tail: `'sung Galaxy A52 128GB, Handy\t€ 499,90\nSamsung Galaxy A52 128GB, Handy\t€ 499,90\nSamsung Galaxy A52 128GB, Handy\t€ 499,90\nSamsung Galaxy A52 128GB, Handy\t€ 499,90'`
- **w4kv2 cell B loss** `B|97` fp16 1.000 (correct_trace, 6008 tok, first margin 3.88) vs w4kv2 0.000 (capped, 9216 tok, first margin 5.75)
  - fp16 tail: `'\nThe step before: 36 - 30 = 6\nThe first step: 34 - 29 = 5\n\nOutput the solution in the required format:\n<Solution>\n34 - 29 = 5\n36 - 30 = 6\n6 * 5 = 30\n</Solution>'`
  - w4kv2 tail: `'0], target: 30. Options for choosing two numbers: [(-2, 29), (-2, 30), (29, 30)].\n  |- Pick two numbers (-2, 29) (numbers left: [30]). Try possible operations.\n'`
- **w4kv2 cell B loss** `B|90` fp16 1.000 (correct_trace, 6181 tok, first margin 4.62) vs w4kv2 0.000 (capped, 9216 tok, first margin 6.5)
  - fp16 tail: `':  \nFinal step: 5 * 10 = 50  \nThe step before: 27 - 22 = 5  \nThe first step: 45 - 18 = 27  \n\n<Solution>  \n45 - 18 = 27  \n27 - 22 = 5  \n5 * 10 = 50  \n</Solution>'`
  - w4kv2 tail: `'\n     |- Try 158 * 45 = 7110. 7110 exceeds the maximum intermediate result, drop this branch.\n     |- Try 158 / 45 = 3.51. 3.51 is a decimal, drop this branch.\n'`
- **w4kv2 cell B win/arm better** `B|152` fp16 0.000 (capped, 9216 tok, first margin 4.62) vs w4kv2 1.000 (correct_trace, 3293 tok, first margin 6.5)
  - fp16 tail: `'ceeds the maximum intermediate result, drop this branch.  \n     |- Try 1404 / 10 = 140.4. 140.4 is a decimal, drop this branch.  \n    |- Try 39 / 36 = 1.08. 1.0'`
  - w4kv2 tail: `' back the solution:\nFinal step: 3 + 12 = 15\nThe step before: 13 - 10 = 3\nThe first step: 39 / 3 = 13\n\n<Solution>\n39 / 3 = 13\n13 - 10 = 3\n3 + 12 = 15\n</Solution>'`
