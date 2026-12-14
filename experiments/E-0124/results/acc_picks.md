| cap | pick (plan) | picked by | seeds done | acc % | KV MB | state MB | vs K3-fp32 (pt ± SE) | vs K3-S20 (pt ± SE) | vs best p1d cell (name) (pt ± SE) |
|---|---|---|---|---|---|---|---|---|---|
| 96 | M96_L8K_lam4 | argmin+lambda_star | 3 (360 rows) | 75.3 | 73.9 | 18.9 | +3.9 ± 2.2 | -2.8 ± 2.0 (K3-S20, 78.1%) | -2.8 ± 2.0 (K3-S20, 78.1%) |
| 128 | M128_L16K_lam4 | argmin+lambda_star | 1 (120 rows) | 79.2 | 107.5 | 17.4 | +1.7 ± 3.5 | +0.0 ± 3.9 | -2.5 ± 4.0 (PK432-S20, 80.3%) |
| 160 | M160_L16K_lam16 | argmin | 0 | - | - | - | - | - | - |
| 160 | M160_L16K_lam4 | lambda_star | 1 (120 rows) | 72.5 | 136.8 | 20.0 | -7.5 ± 3.6 | -7.5 ± 4.3 | -13.3 ± 6.3 (K3-S30, 98.0%) |
