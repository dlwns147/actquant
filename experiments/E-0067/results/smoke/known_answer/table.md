| cap | arm | acc | cap rate | mean tokens | failure types |
|---|---|---|---|---|---|
| 1K | fp | 0.600 | 0.400 | 1024 | {'correct': 60, 'cap_open_think': 40} |
| 1K | gga-rtn | 0.200 | 0.800 | 1024 | {'correct': 20, 'cap_open_think': 80} |
| 1K | gga-weyl | 0.300 | 0.700 | 1024 | {'correct': 30, 'cap_open_think': 70} |
| 1K | gga+pw-rtn | 0.380 | 0.620 | 1024 | {'correct': 38, 'cap_open_think': 62} |
| 1K | gga+pw-weyl | 0.400 | 0.600 | 1024 | {'correct': 40, 'cap_open_think': 60} |
| 1K | pace48 | 0.250 | 0.750 | 1024 | {'correct': 25, 'cap_open_think': 75} |

| cap | pair | diff | only hi / only lo | SE(100) | z at 300 |
|---|---|---|---|---|---|
| 1K | gga+pw-rtn - gga-rtn | +0.180 | 18 / 0 | 0.039 | 8.07 |
| 1K | gga-weyl - gga-rtn | +0.100 | 10 / 0 | 0.030 | 5.74 |
| 1K | gga+pw-weyl - gga-weyl | +0.100 | 10 / 0 | 0.030 | 5.74 |
| 1K | fp - gga-weyl | +0.300 | 30 / 0 | 0.046 | 11.28 |
| 1K | gga+pw-weyl - gga+pw-rtn | +0.020 | 2 / 0 | 0.014 | 2.46 |
| 1K | pace48 - gga-weyl | -0.050 | 0 / 5 | 0.022 | -3.95 |
| 1K | fp - gga+pw-weyl | +0.200 | 20 / 0 | 0.040 | 8.62 |
