| cell | ctx limit | thinking | cap | pool | >=16K | >=16K and n_in+32768<=limit | docs |
|---|---|---|---|---|---|---|---|
| dense|html_2k | 40960 | False | 3072 | 9 | 9 | 0 | 0 |
| dense|lbv2 | 40960 | False | 1024 | 104 | 104 | 0 | 0 |
| dense|ru_mk3 | 40960 | False | 128 | 300 | 300 | 0 | 0 |
| dense|ru_vt | 40960 | False | 30 | 300 | 300 | 0 | 0 |
| dense|ru_cwe | 40960 | False | 120 | 300 | 300 | 0 | 0 |
| dense|ru_qa2 | 40960 | False | 32 | 300 | 300 | 0 | 0 |
| hybrid|html_2k | 65536 | False | 3072 | 20 | 20 | 10 | 10 |
| hybrid|lbv2 | 65536 | False | 1024 | 159 | 159 | 89 | 88 |
| hybrid|ru_mk3 | 65536 | False | 128 | 300 | 300 | 300 | 300 |
| hybrid|ru_vt | 65536 | False | 30 | 300 | 300 | 300 | 300 |
| hybrid|ru_cwe | 65536 | False | 120 | 300 | 300 | 300 | 300 |
| hybrid|ru_qa2 | 65536 | False | 32 | 300 | 300 | 300 | 300 |

Paired binary outcomes, var(mean diff) = (d - delta^2)/n, d = discordant share. 95% two-sided half-width at a tie (points):

| n | d=2% | 5% | 7.3% | 10% | 15% | 20% |
|---|---|---|---|---|---|---|
| 48 | 4.00 | 6.33 | 7.64 | 8.95 | 10.96 | 12.65 |
| 89 | 2.94 | 4.65 | 5.61 | 6.57 | 8.05 | 9.29 |
| 159 | 2.20 | 3.48 | 4.20 | 4.92 | 6.02 | 6.95 |
| 300 | 1.60 | 2.53 | 3.06 | 3.58 | 4.38 | 5.06 |
| 700 | 1.05 | 1.66 | 2.00 | 2.34 | 2.87 | 3.31 |
| 960 | 0.89 | 1.41 | 1.71 | 2.00 | 2.45 | 2.83 |

Items needed (n): KVTuner non-inferiority (tie, lower bound >= -2) and PM-KVQ superiority (+5, 80% power):

| d | n for NI -2 | n for +5 superiority |
|---|---|---|
| 0.020 | 193 | 55 |
| 0.050 | 481 | 150 |
| 0.073 | 702 | 222 |
| 0.100 | 961 | 307 |
| 0.150 | 1441 | 464 |
| 0.200 | 1921 | 621 |
| 0.250 | 2401 | 778 |

Largest d at which a tie clears -2 with n items: d_max = (0.02/1.96)^2 n -> n=89: 0.93%, n=700: 7.29%, n=960: 10.00%.
