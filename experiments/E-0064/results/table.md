| model | arm | n | acc | cap hits | median tok | stop tokens | ent mean (ok / wrong) | margin med (ok / wrong) | bits/value | ftypes |
|---|---|---|---|---|---|---|---|---|---|---|
| 4B | rtn8 | 300 | 0.177 | 0.823 | 4096 | {'None': 247, '248046': 53} | 0.26 / 0.53 | 8.50 / 4.25 | 8.3750 | {'cap_open_think': 246, 'correct': 53, 'cap_after_think': 1} |
| 4B | weyl8 | 300 | 0.420 | 0.580 | 4096 | {'None': 174, '248046': 126} | 0.32 / 0.62 | 8.00 / 3.50 | 8.3750 | {'correct': 126, 'cap_open_think': 167, 'cap_after_think': 7} |
| 4B | ef8 | 300 | 0.480 | 0.513 | 4096 | {'None': 154, '248046': 146} | 0.28 / 0.56 | 9.06 / 3.88 | 24.3750 | {'correct': 144, 'cap_open_think': 146, 'cap_after_think': 8, 'wrong_number': 2} |
| 4B | ef62 | 300 | 0.107 | 0.893 | 4096 | {'None': 268, '248046': 32} | 0.27 / 0.57 | 8.38 / 4.06 | 8.3750 | {'correct': 32, 'cap_open_think': 266, 'cap_after_think': 2} |
| 4B | pace48 | 300 | 0.427 | 0.573 | 4096 | {'None': 172, '248046': 128} | 0.29 / 0.55 | 8.75 / 4.12 | 6.4375 | {'correct': 128, 'cap_open_think': 163, 'cap_after_think': 9} |
| 4B | fp | 300 | 0.470 | 0.530 | 4096 | {'None': 159, '248046': 141} | 0.29 / 0.56 | 8.62 / 3.88 | nan | {'correct': 141, 'cap_open_think': 150, 'cap_after_think': 9} |
| 2B | rtn8 | 300 | 0.033 | 0.967 | 4096 | {'None': 290, '248046': 10} | 0.36 / 0.76 | 6.94 / 2.81 | 8.3750 | {'cap_open_think': 289, 'correct': 10, 'cap_open_think+loop': 1} |
| 2B | weyl8 | 300 | 0.050 | 0.950 | 4096 | {'None': 285, '248046': 15} | 0.44 / 0.72 | 5.50 / 3.12 | 8.3750 | {'cap_open_think': 272, 'cap_open_think+loop': 13, 'correct': 15} |
| 2B | ef8 | 300 | 0.167 | 0.833 | 4096 | {'None': 250, '248046': 50} | 0.41 / 0.73 | 6.12 / 2.75 | 24.3750 | {'cap_open_think': 246, 'correct': 50, 'cap_after_think': 4} |
| 2B | ef62 | 300 | 0.010 | 0.990 | 4096 | {'None': 297, '248046': 3} | 0.31 / 0.80 | 7.75 / 2.75 | 8.3750 | {'cap_open_think': 296, 'cap_after_think': 1, 'correct': 3} |
| 2B | pace48 | 300 | 0.110 | 0.890 | 4096 | {'None': 267, '248046': 33} | 0.40 / 0.75 | 6.38 / 2.75 | 6.6875 | {'cap_open_think': 267, 'correct': 33} |
| 2B | fp | 300 | 0.167 | 0.830 | 4096 | {'None': 249, '248046': 51} | 0.37 / 0.72 | 6.69 / 2.88 | nan | {'cap_open_think': 243, 'cap_after_think': 6, 'correct': 50, 'wrong_number': 1} |
