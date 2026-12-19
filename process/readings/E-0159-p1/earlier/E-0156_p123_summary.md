# E-0156 p1-p3, seeds 0-3, 120 items x 2 tasks (tables: ana156p3_s0123.json; facts only)
Simultaneous 95% intervals are within a byte point and task. Bytes by formula, not measured. K3 KV g128, cap 16,384, cap hit = wrong.
| point | arm | MATH % (cap hit %) | diff [sim 95%] | Zebra % (cap hit %) | diff [sim 95%] |
|---|---|---|---|---|---|
| 5.79 b/value | Eq. 8 DP | 73.96 (21.9) | ref | 88.75 (8.8) | ref |
| | GGA+PW rule | 72.50 (23.8) | -1.46 [-6.04,+3.13] | 85.21 (11.2) | -3.54 [-7.05,-0.03] |
| | STEP+PW | 61.46 (35.6) | -12.50 [-17.67,-7.33] | 69.17 (27.7) | -19.58 [-25.21,-13.96] |
| 6.44 b/value | Eq. 8 DP | 74.17 (22.9) | ref | 88.12 (8.3) | ref |
| | GGA+PW rule | 76.25 (19.6) | +2.08 [-1.36,+5.53] | 91.04 (7.3) | +2.92 [-0.24,+6.08] |
| | PACE-4/8 | 64.17 (32.3) | -10.00 [-14.17,-5.83] | 80.83 (16.5) | -7.29 [-11.88,-2.71] |
| 6,998,368 B | Eq. 8 DP {2,3,4,6,8} (P52DB7) | 44.58 (54.8) | ref | 22.92 (73.3) | ref |
| | Eq. 8 DP {2,4,6,8} | 40.42 (58.1) | -4.17 [-8.39,+0.06] | 20.42 (76.5) | -2.50 [-8.12,+3.12] |
| | DP over STEP price (adaptation) | 11.67 (88.3) | -32.92 [-40.62,-25.21] | 0.00 (99.8) | -22.92 [-29.17,-16.66] |
| | DP over PACE price (adaptation) | 11.88 (87.9) | -32.71 [-40.01,-25.41] | 0.00 (100) | -22.92 [-29.17,-16.66] |
| any | fp32 state, same K3 KV | 75.21 (20.6) | | 90.00 (6.5) | |
fp32 state minus the DP: 5.79 b +1.25 (se 1.86) / +1.25 (se 1.38); 6.44 b +1.04 (1.67) / +1.88 (1.50); 7 MB +30.62 (3.26) / +67.08 (3.08).

Outputs (rep156_outputs.txt): of the capped outputs few repeat literally (4K-character windows to the end with zlib ratio < 0.2): P52DB7 2 of 615, STEP-price 7 MB 27 of 903, PACE-price 19 of 902. Six capped outputs of the worst arm (STEP price, 7 MB) read at five places: fluent text that keeps re-checking clues or an answer already found ("So n = 29. Wait, did I miss anything?"), no gibberish seen.
Not run: seeds 4-7, RULER-hard 8/16/32K, measured peak, GGA+PW rule at 7 MB on these items.
Correction after the Codex reading (12-19 09:4x): all sizes are nominal. PACE-4/8 ran with fp32 scales while its 6.4375 b/value prices 16-bit scales; keeping fp32 scales would be 6.9375 b/value. The difference favours PACE.
