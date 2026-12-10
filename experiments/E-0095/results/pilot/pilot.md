# E-0095 timing pilot (first 8 items per cell, bs 8)

| model | arm | endpoint | n | wall s | gen tokens | tok/s | cap rate | acc |
|---|---|---|---|---|---|---|---|---|
| q35_4b | awqonly | nothink_greedy | 8 | 23 | 2895 | 125 | 0.00 | 0.875 |
| q35_4b | awqonly | think_sample | 8 | 568 | 50582 | 89 | 0.00 | 1.000 |
| q35_4b | awqclipstd | nothink_greedy | 8 | 21 | 2979 | 139 | 0.00 | 1.000 |
| q35_4b | awqclipstd | think_sample | 8 | 422 | 56044 | 133 | 0.00 | 1.000 |
| q35_2b | awqonly | nothink_greedy | 8 | 25 | 4899 | 194 | 0.25 | 0.625 |
| q35_2b | awqonly | think_sample | 8 | 477 | 102664 | 215 | 0.62 | 0.375 |
| q35_2b | awqclipstd | nothink_greedy | 8 | 25 | 4174 | 169 | 0.25 | 0.625 |
| q35_2b | awqclipstd | think_sample | 8 | 424 | 117453 | 277 | 0.75 | 0.250 |
| q3_4b | awqonly | nothink_greedy | 8 | 14 | 2556 | 185 | 0.00 | 0.875 |
| q3_4b | awqonly | think_sample | 8 | 109 | 18350 | 169 | 0.00 | 1.000 |
| q3_4b | awqclipstd | nothink_greedy | 8 | 22 | 2802 | 128 | 0.00 | 0.875 |
| q3_4b | awqclipstd | think_sample | 8 | 297 | 22492 | 76 | 0.00 | 1.000 |
| q3_17b | awqonly | nothink_greedy | 8 | 22 | 2882 | 131 | 0.12 | 0.625 |
| q3_17b | awqonly | think_sample | 8 | 160 | 25523 | 159 | 0.00 | 0.875 |
| q3_17b | awqclipstd | nothink_greedy | 8 | 17 | 2847 | 166 | 0.00 | 0.750 |
| q3_17b | awqclipstd | think_sample | 8 | 132 | 20878 | 158 | 0.00 | 0.875 |

## paired discordance, think, ours (awqclipstd) vs awqonly, and attainable 95% half-width 1.96*sqrt(d/n)

| model | pilot n | ours-only / awqonly-only | d (pilot) | hw n=300 | hw n=200 | hw n=150 | hw n=300 at d=0.10 | hw n=300 at d=0.20 |
|---|---|---|---|---|---|---|---|---|
| q35_4b | 8 | 0 / 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.036 | 0.051 |
| q35_2b | 8 | 0 / 1 | 0.125 | 0.040 | 0.049 | 0.057 | 0.036 | 0.051 |
| q3_4b | 8 | 0 / 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.036 | 0.051 |
| q3_17b | 8 | 0 / 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.036 | 0.051 |

NO HARM needs the lower bound of (ours - awqonly) above -0.05: with a true difference near 0 this needs a half-width below 0.05, i.e. d below 0.0007 * n (n = 300: d < 0.19; n = 200: d < 0.13).
