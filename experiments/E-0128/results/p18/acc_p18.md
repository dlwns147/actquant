### MATH (fresh120_p12, 2 seeds, accuracy %)

| arm | plan | mean peak MB (actual) | acc % ± SE | mean n_gen | cap hits (240) |
|---|---|---|---|---|---|
| D82 | ours: K3 + DP state | 77.5 | 76.2 ± 3.3 | 8059 | 46 |
| G82 | K3 + GGA+PW rule state (KIVI K3 KV) | 83.0 | 71.2 ± 3.7 | 8884 | 59 |
| PKG82 | PM-KVQ + GGA+PW rule state (G9) | 82.1 | 70.0 ± 3.8 | 8603 | 64 |
| D93 | ours: K3 + DP state | 92.0 | 78.8 ± 3.2 | 8601 | 40 |
| G93 | K3 + GGA+PW rule state (G20) | 96.1 | 72.1 ± 3.4 | 9205 | 59 |
| PKG93 | PM-KVQ + G20 rule state | 93.6 | 67.5 ± 3.7 | 9354 | 71 |
| PKG93b | PM-KVQ + G9 rule state, later thresholds | 94.3 | 66.7 ± 3.9 | 8809 | 74 |
| F3 | KIVI g128 K3 + fp32 state | 121.5 | 75.0 ± 3.2 | 8801 | 51 |
| PKF | PM-KVQ + fp32 state (all-2-bit floor; 82/93 MB infeasible) | 111.0 | 61.7 ± 3.8 | 10498 | 88 |

| pair (A − B) | peak A / B (MB) | diff pt ± paired SE |
|---|---|---|
| D82 − PKG82 | 77.5 / 82.1 | +6.2 ± 2.4 |
| D93 − PKG93 | 92.0 / 93.6 | +11.2 ± 2.6 |
| D93 − PKG93b | 92.0 / 94.3 | +12.1 ± 2.8 |
| D82 − PKF | 77.5 / 111.0 | +14.6 ± 2.7 |
| D93 − PKF | 92.0 / 111.0 | +17.1 ± 3.0 |
| D82 − G82 | 77.5 / 83.0 | +5.0 ± 2.4 |
| D93 − G93 | 92.0 / 96.1 | +6.7 ± 2.8 |
| D93 − F3 | 92.0 / 121.5 | +3.8 ± 2.8 |

### ZebraLogic (zebra120, 2 seeds, cell accuracy %)

| arm | plan | mean peak MB (actual) | acc % ± SE | mean n_gen | cap hits (240) |
|---|---|---|---|---|---|
| ZD82 | ours: K3 + DP state | 132.8 | 22.4 ± 3.4 | 15221 | 185 |
| ZG82 | K3 + GGA+PW rule state | 134.8 | 19.0 ± 3.2 | 15515 | 195 |
| ZD93 | ours: K3 + DP state | 141.1 | 34.3 ± 3.7 | 14826 | 157 |
| ZG93 | K3 + GGA+PW rule state | 142.7 | 29.7 ± 3.7 | 15053 | 168 |
| ZF3 | KIVI g128 K3 + fp32 state | 169.4 | 33.2 ± 3.7 | 14842 | 162 |

| pair (A − B) | peak A / B (MB) | diff pt ± paired SE |
|---|---|---|
| ZD82 − ZG82 | 132.8 / 134.8 | +3.4 ± 2.3 |
| ZD93 − ZG93 | 141.1 / 142.7 | +4.6 ± 3.2 |
| ZD93 − ZF3 | 141.1 / 169.4 | +1.1 ± 2.7 |
| ZD82 − ZF3 | 132.8 / 169.4 | -10.7 ± 2.7 |

### ZebraLogic exact-match %

| arm | plan | mean peak MB (actual) | acc % ± SE | mean n_gen | cap hits (240) |
|---|---|---|---|---|---|
| ZD82 | ours: K3 + DP state | 132.8 | 21.2 ± 3.3 | 15221 | 185 |
| ZG82 | K3 + GGA+PW rule state | 134.8 | 17.1 ± 3.0 | 15515 | 195 |
| ZD93 | ours: K3 + DP state | 141.1 | 30.8 ± 3.7 | 14826 | 157 |
| ZG93 | K3 + GGA+PW rule state | 142.7 | 27.9 ± 3.7 | 15053 | 168 |
| ZF3 | KIVI g128 K3 + fp32 state | 169.4 | 29.6 ± 3.7 | 14842 | 162 |

| pair (A − B) | peak A / B (MB) | diff pt ± paired SE |
|---|---|---|
| ZD82 − ZG82 | 132.8 / 134.8 | +4.2 ± 2.4 |
| ZD93 − ZG93 | 141.1 / 142.7 | +2.9 ± 3.2 |
| ZD93 − ZF3 | 141.1 / 169.4 | +1.2 ± 2.8 |
| ZD82 − ZF3 | 132.8 / 169.4 | -8.3 ± 2.7 |

