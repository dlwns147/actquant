# E-0128 p24/p25 runs done by the PI (numbers only)
Deployment for all accuracy: Qwen3.5-4B, W4 AWQ (awqclipstd), MATH p12 dev items (120), seeds as listed, paired over items (mean over seeds per item, SE over 120 items), accuracy in %.
Arms: D = K3 KV (KIVI g128) + per-head-group DP state allocation from gradient (Eq. 8) head costs. G = K3 + GGA+PW rule state. DW = K3 + DP state from one-score JSD unit costs. JW = one-score joint DP over KV units and state units (same JSD unit costs, alpha=1, length-bin weighted). J (p12) = joint DP with KV chunked-JSD costs + gradient state costs x fitted alpha. K2D72 = K2 KV + gradient DP state.
Unit costs (p24b): chunked-128 JSD vs original bf16 teacher, W16 (bf16) student with the unit quantized, 120 traces, 4 length bins 0-2K/2-4K/4-8K/8-16K, paired diff vs base. Bin 0: 528/528 units resolved, 0 negative, median SE 2.7e-7. Later bins ~half within 2 SE.
p25 (40 traces): harness deterministic; W16-student SE 4-8x below W4-student; Spearman(W16,W4) 0.82; unit rank across bins Spearman 0.95 (state 0.92-0.93); KV:state total cost ratio by bin 2.1/2.6/1.5/0.8.
Additivity (W16 student, whole plan measured / sum of unit costs, per bin): 0.24-0.47 / 0.53-0.72 / 0.39-0.51 / 0.12-0.17; order kept. Measured whole-plan bin-0 JSD excess: DW93 3.27e-4 vs D93 3.23e-4; JW93 1.54e-4 vs p12 J93 1.67e-4; DW82 3.62e-4 vs D82 3.66e-4.

## Accuracy
| budget | contrast | seeds | A | B | A-B |
|---|---|---|---|---|---|
| 93 MB | JW93 (K4x8+K3x8, state 10.9 MB) vs D93 (K3, state 20 MB) | 4 | 79.0 | 78.8 | +0.2±1.7 |
| 93 | DW93 vs D93 (same K3, same state bytes) | 4 | | | 0.0±2.0 |
| 93 | JW93 vs G93 | 4 | | | +4.8±1.7 |
| 93 | JW93 vs p12 J93 | 4 | | | +3.5±1.7 |
| 87 | JW87 vs DW87 | 4 | 77.9 | 79.4 | -1.5±1.9 |
| 82 | JW82 (K3x15+one V2, state 10.2 MB) vs D82 (K3, state 9.08 MB) | 6 | 78.6 | 77.5 | +1.1±1.4 |
| 82 | DW82 vs D82 (same K3, same state bytes) | 6 | 73.6 | 77.5 | -3.9±1.5 |
| 82 | JW82 vs DW82 | 6 | 78.6 | 73.6 | +5.0±1.5 |
| 82 | JW82 vs G82 | 6 vs 4 | 78.6 | 72.3 | +6.3±1.6 |
| 77 | JW77 | 4 | 72.7 | | vs JW72 +5.6±1.6, vs JW82 -4.8±1.7 |
| 72 | JW72 vs J72 (IDENTICAL KV plan, same state bytes 9.16 MB; state from JSD vs gradient costs) | 6 | 67.5 | 71.5 | -4.0±1.6 |
| 72 | JW72 vs K2D72 | 4 | 67.1 | 62.3 | +4.8±1.9 |
| 72 | JW72 vs G (K3, ~7 MB GGA state) | 4 | 67.1 | 23.1 | +44.0±3.2 |
State bit histograms over 768 group entries (72 MB): JW72 {2:256,4:216,6:176,8:120}; J72 {2:293,4:189,6:164,8:112,16:10}.
