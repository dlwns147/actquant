| cap | arm | acc | cap rate | mean tokens | failure types |
|---|---|---|---|---|---|
| 8K | fp | 0.770 | 0.230 | 4278 | {'cap_open_think': 22, 'correct': 77, 'cap_after_think': 1} |
| 8K | gga-rtn | 0.650 | 0.350 | 5401 | {'correct': 65, 'cap_open_think': 35} |
| 8K | gga-weyl | 0.600 | 0.400 | 5135 | {'cap_open_think': 39, 'correct': 60, 'cap_after_think': 1} |
| 8K | gga+pw-rtn | 0.800 | 0.190 | 3969 | {'cap_open_think': 19, 'correct': 80, 'wrong_number': 1} |
| 8K | gga+pw-weyl | 0.700 | 0.290 | 4734 | {'cap_open_think': 28, 'correct': 70, 'cap_after_think': 1, 'wrong_number': 1} |
| 8K | pace48 | 0.770 | 0.220 | 4581 | {'cap_open_think': 21, 'correct': 77, 'wrong_number': 1, 'cap_after_think': 1} |
| 4K | fp | 0.540 | 0.460 | 2877 | {'cap_open_think': 44, 'correct': 54, 'cap_after_think': 2} |
| 4K | gga-rtn | 0.340 | 0.660 | 3340 | {'cap_open_think': 65, 'correct': 34, 'cap_after_think': 1} |
| 4K | gga-weyl | 0.410 | 0.590 | 3161 | {'cap_open_think': 57, 'correct': 41, 'cap_after_think': 2} |
| 4K | gga+pw-rtn | 0.580 | 0.420 | 2835 | {'cap_open_think': 38, 'correct': 58, 'cap_after_think': 4} |
| 4K | gga+pw-weyl | 0.460 | 0.540 | 3125 | {'cap_open_think': 52, 'correct': 46, 'cap_after_think': 2} |
| 4K | pace48 | 0.450 | 0.550 | 3065 | {'cap_open_think': 51, 'correct': 45, 'cap_after_think': 4} |

| cap | pair | diff | only hi / only lo | SE(100) | z at 300 |
|---|---|---|---|---|---|
| 8K | gga+pw-rtn - gga-rtn | +0.150 | 19 / 4 | 0.046 | 5.67 |
| 8K | gga-weyl - gga-rtn | -0.050 | 10 / 15 | 0.050 | -1.73 |
| 8K | gga+pw-weyl - gga-weyl | +0.100 | 21 / 11 | 0.056 | 3.10 |
| 8K | fp - gga-weyl | +0.170 | 19 / 2 | 0.043 | 6.88 |
| 8K | gga+pw-weyl - gga+pw-rtn | -0.100 | 4 / 14 | 0.041 | -4.18 |
| 8K | pace48 - gga-weyl | +0.170 | 21 / 4 | 0.047 | 6.23 |
| 8K | fp - gga+pw-weyl | +0.070 | 13 / 6 | 0.043 | 2.80 |
| 4K | gga+pw-rtn - gga-rtn | +0.240 | 29 / 5 | 0.053 | 7.78 |
| 4K | gga-weyl - gga-rtn | +0.070 | 17 / 10 | 0.052 | 2.34 |
| 4K | gga+pw-weyl - gga-weyl | +0.050 | 18 / 13 | 0.056 | 1.55 |
| 4K | fp - gga-weyl | +0.130 | 23 / 10 | 0.056 | 4.00 |
| 4K | gga+pw-weyl - gga+pw-rtn | -0.120 | 10 / 22 | 0.056 | -3.74 |
| 4K | pace48 - gga-weyl | +0.040 | 15 / 11 | 0.051 | 1.36 |
| 4K | fp - gga+pw-weyl | +0.080 | 17 / 9 | 0.051 | 2.74 |
