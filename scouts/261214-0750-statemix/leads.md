## L1
- Source: E-0118 p2/p3 (observations lines 1-3): a per-head knapsack state plan with an fp32 option (S20: 19 fp32 / 331 fp16 / rest 2-8 b; S30: 158 fp32 / 491 fp16) beats PK by +9.4 / +8.9 at 128 MB and +5.0 / +7.2 at 160 MB; plain all-fp16 (ALL16, more bytes) does not (+3.6 / -0.6); S-9 (GGA@4+PW) is best at 80 MB; path control ALL32f = PK exactly.
- Question: is a cap- and length-sized per-head state precision plan (fp32 heads kept, the rest mixed), co-sized with the KV schedule, the D1 method, and how is it chosen per (cap, output length) — a calibration-time search, an online rule, or a table?
## L2
- Source: the same table: the best state size changes with the cap (80 MB: 9 MB state; 96: 9-20 MB; 128: 20 MB; 160: 30 MB).
- Question: what decides the state/KV split point per cap and per output-length stratum, and can a search find it from cheap calibration signals rather than full generations?
