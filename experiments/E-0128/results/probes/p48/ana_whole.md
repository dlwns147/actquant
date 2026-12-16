## 1. whole-plan JSD (x1e-4, 128 windows, 65,536 scored positions at stride 128), paired SE over windows

U_base: stride 128 1.517, stride 1 2.393

| plan | whole s128 | s128 - U_base ± SE | whole s1 | s1 - U_base ± SE |
|---|---|---|---|---|
| AQ82s | 15.65 | 14.13 ± 0.78 | 31.17 | 28.77 ± 1.05 |
| AQJ72s | 38.43 | 36.91 ± 1.49 | 54.00 | 51.60 ± 1.59 |
| AQJ82s | 16.27 | 14.75 ± 0.79 | 28.17 | 25.78 ± 1.05 |
| AQJ93s | 10.00 | 8.48 ± 0.46 | 19.19 | 16.80 ± 0.83 |
| DG82 | 15.93 | 14.41 ± 0.80 | 30.89 | 28.50 ± 1.10 |
| JG72 | 36.72 | 35.20 ± 1.48 | 50.50 | 48.11 ± 1.73 |
| D93 | 14.61 | 13.09 ± 0.75 | 15.74 | 13.35 ± 0.77 |
| G82 | 16.36 | 14.84 ± 0.81 | 37.20 | 34.80 ± 1.23 |
| DW82 | 16.02 | 14.50 ± 0.82 | 33.51 | 31.11 ± 1.32 |
| X72kv | 37.92 | 36.40 ± 1.39 | 54.14 | 51.75 ± 1.61 |
| X72st | 36.17 | 34.65 ± 1.44 | 50.81 | 48.42 ± 1.77 |
| A72f3 | 28.56 | 27.05 ± 1.19 | 87.96 | 85.56 ± 2.34 |
| A93f3 | 9.43 | 7.92 ± 0.43 | 20.51 | 18.12 ± 0.86 |

Paired whole-JSD differences (x1e-4, over 128 windows; differs / same stated):

| a - b | s128 | s1 | differs | same |
|---|---|---|---|---|
| X72kv - JG72 | +1.20 ± 0.65 | +3.64 ± 0.60 | KV plan JG72 -> AQJ72s (state JG72 kept) | state plan, 72 MB |
| X72st - JG72 | -0.54 ± 0.31 | +0.31 ± 0.44 | state plan JG72 -> AQJ72s (KV JG72 kept) | KV plan |
| AQJ72s - X72kv | +0.51 ± 0.27 | -0.15 ± 0.40 | state plan JG72 -> AQJ72s (KV AQJ72s kept) | KV plan |
| AQJ72s - X72st | +2.25 ± 0.67 | +3.19 ± 0.66 | KV plan JG72 -> AQJ72s (state AQJ72s kept) | state plan |
| AQJ72s - JG72 | +1.71 ± 0.65 | +3.49 ± 0.61 | both | 72 MB |
| A72f3 - JG72 | -8.15 ± 0.86 | +37.45 ± 1.29 | KV floor 3, ledger 80 vs 72 | protocol |
| A93f3 - D93 | -5.18 ± 0.45 | +4.77 ± 0.49 | joint DP floor 3 (state 12.3 vs 20.0 MB) | measured peak ~91.2 |
| A93f3 - AQJ93s | -0.57 ± 0.17 | +1.32 ± 0.40 | budget 93.33 vs 93.10 ledger | DP, floor non-binding |

## 2. rank agreement, whole JSD vs MATH accuracy (9 arms; lower JSD should mean higher accuracy; coefficients below are of (-JSD) vs accuracy)

| arm | acc % | whole s128 | whole s1 | rank acc | rank -JSD s128 | rank -JSD s1 |
|---|---|---|---|---|---|---|
| AQ82s | 78.12 | 15.65 | 31.17 | 4.0 | 3.0 | 5.0 |
| AQJ72s | 69.79 | 38.43 | 54.00 | 9.0 | 9.0 | 9.0 |
| AQJ82s | 80.83 | 16.27 | 28.17 | 1.0 | 6.0 | 3.0 |
| AQJ93s | 76.04 | 10.00 | 19.19 | 6.0 | 1.0 | 2.0 |
| DG82 | 78.54 | 15.93 | 30.89 | 3.0 | 4.0 | 4.0 |
| DW82 | 74.38 | 16.02 | 33.51 | 7.0 | 5.0 | 6.0 |
| D93 | 79.17 | 14.61 | 15.74 | 2.0 | 2.0 | 1.0 |
| JG72 | 76.88 | 36.72 | 50.50 | 5.0 | 8.0 | 8.0 |
| G82 | 73.75 | 16.36 | 37.20 | 8.0 | 7.0 | 7.0 |

- stride 128: Spearman +0.450, Kendall tau +0.333

- stride 1: Spearman +0.717, Kendall tau +0.611

Discordant pairs, stride 128 (acc says A > B by Δacc ± SE, whole JSD says B better by ΔJSD ± SE):
- AQ82s > AQJ93s: Δacc +2.08 ± 1.91 pt (1.1 SE); JSD AQ82s - AQJ93s = +5.65 ± 0.45 e-4 (12.5 SE)
- AQJ82s > AQ82s: Δacc +2.71 ± 1.67 pt (1.6 SE); JSD AQJ82s - AQ82s = +0.62 ± 0.25 e-4 (2.5 SE)
- AQJ82s > AQJ93s: Δacc +4.79 ± 1.73 pt (2.8 SE); JSD AQJ82s - AQJ93s = +6.26 ± 0.48 e-4 (13.1 SE)
- AQJ82s > DG82: Δacc +2.29 ± 1.59 pt (1.4 SE); JSD AQJ82s - DG82 = +0.33 ± 0.23 e-4 (1.5 SE)
- AQJ82s > DW82: Δacc +6.46 ± 1.46 pt (4.4 SE); JSD AQJ82s - DW82 = +0.25 ± 0.28 e-4 (0.9 SE)
- AQJ82s > D93: Δacc +1.67 ± 1.82 pt (0.9 SE); JSD AQJ82s - D93 = +1.66 ± 0.25 e-4 (6.6 SE)
- DG82 > AQ82s: Δacc +0.42 ± 1.62 pt (0.3 SE); JSD DG82 - AQ82s = +0.29 ± 0.23 e-4 (1.2 SE)
- DG82 > AQJ93s: Δacc +2.50 ± 1.93 pt (1.3 SE); JSD DG82 - AQJ93s = +5.93 ± 0.47 e-4 (12.7 SE)
- D93 > AQJ93s: Δacc +3.12 ± 1.91 pt (1.6 SE); JSD D93 - AQJ93s = +4.61 ± 0.42 e-4 (10.9 SE)
- JG72 > AQJ93s: Δacc +0.83 ± 1.85 pt (0.5 SE); JSD JG72 - AQJ93s = +26.72 ± 1.16 e-4 (23.0 SE)
- JG72 > DW82: Δacc +2.50 ± 1.71 pt (1.5 SE); JSD JG72 - DW82 = +20.70 ± 0.85 e-4 (24.3 SE)
- JG72 > G82: Δacc +3.12 ± 1.86 pt (1.7 SE); JSD JG72 - G82 = +20.35 ± 0.85 e-4 (23.9 SE)

Discordant pairs, stride 1 (acc says A > B by Δacc ± SE, whole JSD says B better by ΔJSD ± SE):
- AQ82s > AQJ93s: Δacc +2.08 ± 1.91 pt (1.1 SE); JSD AQ82s - AQJ93s = +11.98 ± 0.58 e-4 (20.5 SE)
- AQJ82s > AQJ93s: Δacc +4.79 ± 1.73 pt (2.8 SE); JSD AQJ82s - AQJ93s = +8.98 ± 0.48 e-4 (18.5 SE)
- AQJ82s > D93: Δacc +1.67 ± 1.82 pt (0.9 SE); JSD AQJ82s - D93 = +12.42 ± 0.52 e-4 (24.1 SE)
- DG82 > AQJ93s: Δacc +2.50 ± 1.93 pt (1.3 SE); JSD DG82 - AQJ93s = +11.70 ± 0.58 e-4 (20.3 SE)
- JG72 > AQJ93s: Δacc +0.83 ± 1.85 pt (0.5 SE); JSD JG72 - AQJ93s = +31.31 ± 1.14 e-4 (27.5 SE)
- JG72 > DW82: Δacc +2.50 ± 1.71 pt (1.5 SE); JSD JG72 - DW82 = +17.00 ± 0.81 e-4 (21.0 SE)
- JG72 > G82: Δacc +3.12 ± 1.86 pt (1.7 SE); JSD JG72 - G82 = +13.31 ± 0.86 e-4 (15.5 SE)

## 3. accuracy seeds 6-9 (480 rows), cap-hit, measured mean peak

| arm | tag | acc % | cap-hit % | mean peak MB | n_gen |
|---|---|---|---|---|---|
| AQ82s | P47AQ82s | 78.12 | 17.9 | 76.07 | 7844 |
| AQJ72s | P47AQJ72s | 69.79 | 26.5 | 73.15 | 8968 |
| AQJ82s | P47AQJ82s | 80.83 | 15.6 | 75.07 | 7671 |
| AQJ93s | P47AQJ93s | 76.04 | 19.8 | 89.45 | 8269 |
| DG82 | P39DG6 | 78.54 | 17.5 | 77.94 | 8124 |
| DW82 | P39DW6 | 74.38 | 22.1 | 80.54 | 8513 |
| D93 | P46D93 | 79.17 | 16.5 | 91.24 | 8478 |
| JG72 | P46JG72 | 76.88 | 19.8 | 70.46 | 8478 |
| G82 | P46G82 | 73.75 | 22.7 | 80.30 | 8480 |

Paired (item-clustered SE, 120 items):

| a - b | diff pt ± SE | differs | same |
|---|---|---|---|
| AQJ72s - JG72 | -7.08 ± 1.75 | both | 72 MB ledger |
