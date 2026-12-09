| cap | arm | bits/value | acc | cap rate | loop rate | mean tokens | margin med | failure types |
|---|---|---|---|---|---|---|---|---|
| 8K | rtn6 | 6.3750 | 0.050 | 0.950 | 0.030 | 7901 | 3.424 | {'cap_open_think': 95, 'correct': 5} |
| 8K | weyl6 | 6.3751 | 0.060 | 0.640 | 0.640 | 6554 | 6.569 | {'cap_open_think': 56, 'cap_after_think': 8, 'stop_open_think': 23, 'correct': 6, 'wrong_number': 3, 'no_number': 4} |
| 8K | rtn7 | 7.3750 | 0.090 | 0.910 | 0.000 | 7772 | 3.976 | {'cap_open_think': 91, 'correct': 9} |
| 8K | weyl7 | 7.3751 | 0.390 | 0.550 | 0.530 | 5826 | 6.606 | {'correct': 39, 'cap_open_think': 46, 'cap_after_think': 9, 'stop_open_think': 5, 'wrong_number': 1} |
| 8K | rtn6a | 6.0000 | 0.000 | 0.990 | 0.030 | 8127 | 1.636 | {'cap_open_think': 76, 'cap_after_think': 23, 'wrong_number': 1} |
| 8K | weyl6a | 6.0001 | 0.000 | 0.000 | 0.000 | 238 | 0.794 | {'stop_open_think': 82, 'no_number': 8, 'wrong_number': 10} |
| 8K | fp | 16.0000 | 0.770 | 0.230 | 0.000 | 4278 | 6.519 | {'cap_open_think': 22, 'correct': 77, 'cap_after_think': 1} |
| 8K | pace48 | 6.4375 | 0.770 | 0.220 | 0.010 | 4581 | 6.372 | {'cap_open_think': 21, 'correct': 77, 'wrong_number': 1, 'cap_after_think': 1} |
| 8K | gga+pw-rtn | 4.7467 | 0.800 | 0.190 | 0.000 | 3969 | 6.725 | {'cap_open_think': 19, 'correct': 80, 'wrong_number': 1} |
| 4K | rtn6 | 6.3750 | 0.040 | 0.960 | 0.010 | 3974 | 3.424 | {'cap_open_think': 96, 'correct': 4} |
| 4K | weyl6 | 6.3751 | 0.060 | 0.770 | 0.770 | 3723 | 6.569 | {'cap_open_think': 67, 'cap_after_think': 10, 'correct': 6, 'stop_open_think': 13, 'wrong_number': 2, 'no_number': 2} |
| 4K | rtn7 | 7.3750 | 0.060 | 0.940 | 0.000 | 3988 | 3.976 | {'cap_open_think': 94, 'correct': 6} |
| 4K | weyl7 | 7.3751 | 0.330 | 0.660 | 0.200 | 3358 | 6.606 | {'cap_open_think': 61, 'cap_after_think': 5, 'correct': 33, 'wrong_number': 1} |
| 4K | rtn6a | 6.0000 | 0.000 | 0.990 | 0.040 | 4072 | 1.636 | {'cap_open_think': 88, 'cap_after_think': 11, 'wrong_number': 1} |
| 4K | weyl6a | 6.0001 | 0.000 | 0.000 | 0.000 | 238 | 0.794 | {'stop_open_think': 82, 'no_number': 8, 'wrong_number': 10} |
| 4K | fp | 16.0000 | 0.540 | 0.460 | 0.000 | 2877 | 6.519 | {'cap_open_think': 44, 'correct': 54, 'cap_after_think': 2} |
| 4K | pace48 | 6.4375 | 0.450 | 0.550 | 0.000 | 3065 | 6.372 | {'cap_open_think': 51, 'correct': 45, 'cap_after_think': 4} |
| 4K | gga+pw-rtn | 4.7467 | 0.580 | 0.420 | 0.000 | 2835 | 6.725 | {'cap_open_think': 38, 'correct': 58, 'cap_after_think': 4} |

| cap | pair | acc diff | only hi / only lo | cap diff | SE(n) |
|---|---|---|---|---|---|
| 8K | weyl6 - rtn6 | +0.010 | 4 / 3 | -0.310 | 0.027 |
| 8K | weyl7 - rtn7 | +0.300 | 34 / 4 | -0.360 | 0.054 |
| 8K | weyl6a - rtn6a | +0.000 | 0 / 0 | -0.990 | 0.000 |
| 8K | rtn6a - rtn6 | -0.050 | 0 / 5 | +0.040 | 0.022 |
| 8K | weyl6a - weyl6 | -0.060 | 0 / 6 | -0.640 | 0.024 |
| 8K | rtn7 - rtn6 | +0.040 | 8 / 4 | -0.040 | 0.035 |
| 8K | weyl7 - weyl6 | +0.330 | 35 / 2 | -0.090 | 0.051 |
| 8K | fp - rtn6 | +0.720 | 74 / 2 | -0.720 | 0.049 |
| 8K | fp - weyl6 | +0.710 | 72 / 1 | -0.410 | 0.048 |
| 8K | fp - rtn7 | +0.680 | 68 / 0 | -0.680 | 0.047 |
| 8K | fp - weyl7 | +0.380 | 41 / 3 | -0.320 | 0.055 |
| 8K | fp - rtn6a | +0.770 | 77 / 0 | -0.760 | 0.042 |
| 8K | fp - weyl6a | +0.770 | 77 / 0 | +0.230 | 0.042 |
| 8K | pace48 - weyl6a | +0.770 | 77 / 0 | +0.220 | 0.042 |
| 8K | gga+pw-rtn - weyl6a | +0.800 | 80 / 0 | +0.190 | 0.040 |
| 8K | pace48 - rtn6 | +0.720 | 74 / 2 | -0.730 | 0.049 |
| 4K | weyl6 - rtn6 | +0.020 | 5 / 3 | -0.190 | 0.028 |
| 4K | weyl7 - rtn7 | +0.270 | 30 / 3 | -0.280 | 0.051 |
| 4K | weyl6a - rtn6a | +0.000 | 0 / 0 | -0.990 | 0.000 |
| 4K | rtn6a - rtn6 | -0.040 | 0 / 4 | +0.030 | 0.020 |
| 4K | weyl6a - weyl6 | -0.060 | 0 / 6 | -0.770 | 0.024 |
| 4K | rtn7 - rtn6 | +0.020 | 6 / 4 | -0.020 | 0.032 |
| 4K | weyl7 - weyl6 | +0.270 | 29 / 2 | -0.110 | 0.049 |
| 4K | fp - rtn6 | +0.500 | 52 / 2 | -0.500 | 0.054 |
| 4K | fp - weyl6 | +0.480 | 49 / 1 | -0.310 | 0.052 |
| 4K | fp - rtn7 | +0.480 | 48 / 0 | -0.480 | 0.050 |
| 4K | fp - weyl7 | +0.210 | 26 / 5 | -0.200 | 0.052 |
| 4K | fp - rtn6a | +0.540 | 54 / 0 | -0.530 | 0.050 |
| 4K | fp - weyl6a | +0.540 | 54 / 0 | +0.460 | 0.050 |
| 4K | pace48 - weyl6a | +0.450 | 45 / 0 | +0.550 | 0.050 |
| 4K | gga+pw-rtn - weyl6a | +0.580 | 58 / 0 | +0.420 | 0.050 |
| 4K | pace48 - rtn6 | +0.410 | 43 / 2 | -0.410 | 0.053 |
