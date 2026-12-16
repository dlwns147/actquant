# p26 Part A: KV:state split x output-length bin (240 items, seeds [0, 1]; bins by REF4 length)

items per bin: <4K 39, 4-8K 92, 8-16K 109

State allocation rule for EVERY plan: gradient (E-0118 Eq. 8) head costs x alpha 4.6e-4, state-only multi-choice DP on the bytes left after the KV layout (mkp26.py = mkjoint12 DP). KV layout = uniform base + n_up units upgraded one width (units ranked by p12 builder KV cost drop).

| plan | KV widths (K4/K3/K2 units) | mean KV bits | state MB | ledger MB | actual mean peak MB | acc % all | acc <4K | acc 4-8K | acc 8-16K |
|---|---|---|---|---|---|---|---|---|---|
| P72_K2u0 | 0/0/16 | 2.00 | 17.14 | 72.00 | 80.7 | 63.1 ± 2.7 | 93.6 ± 2.7 | 77.7 ± 3.5 | 39.9 ± 4.0 |
| P72_K2u4 | 0/4/12 | 2.25 | 12.58 | 72.00 | 73.8 | 72.9 ± 2.4 | 96.2 ± 2.2 | 82.6 ± 3.1 | 56.4 ± 3.9 |
| P72_K2u8 | 0/8/8 | 2.50 | 8.02 | 72.00 | 77.9 | 64.8 ± 2.8 | 94.9 ± 2.5 | 79.3 ± 3.7 | 41.7 ± 4.1 |
| P82_K2u0 | 0/0/16 | 2.00 | 27.32 | 82.18 | 89.1 | 65.6 ± 2.5 | 89.7 ± 3.3 | 77.2 ± 3.4 | 47.2 ± 3.8 |
| P82_K2u8 | 0/8/8 | 2.50 | 18.20 | 82.18 | 85.1 | 76.0 ± 2.3 | 92.3 ± 2.9 | 85.9 ± 3.0 | 61.9 ± 3.9 |
| P82_K3u0 | 0/16/0 | 3.00 | 9.08 | 82.18 | 77.0 | 78.5 ± 2.3 | 98.7 ± 1.3 | 88.0 ± 2.6 | 63.3 ± 3.9 |
| P82_K3u2 | 2/14/0 | 3.12 | 6.80 | 82.18 | 110.3 | 33.8 ± 2.7 | 73.1 ± 5.8 | 41.3 ± 4.4 | 13.3 ± 2.9 |
| P93_K2u8 | 0/8/8 | 2.50 | 29.12 | 93.10 | 93.3 | 79.0 ± 2.2 | 96.2 ± 2.2 | 88.6 ± 2.6 | 64.7 ± 3.7 |
| P93_K3u0 | 0/16/0 | 3.00 | 20.00 | 93.10 | 93.0 | 80.8 ± 2.2 | 94.9 ± 2.5 | 90.8 ± 2.8 | 67.4 ± 3.7 |
| P93_K3u8 | 8/8/0 | 3.50 | 10.89 | 93.10 | 93.4 | 80.4 ± 2.2 | 97.4 ± 1.8 | 89.7 ± 2.7 | 66.5 ± 3.7 |
| P93_K3u12 | 12/4/0 | 3.75 | 6.33 | 93.10 | 140.3 | 20.4 ± 2.4 | 48.7 ± 7.2 | 23.9 ± 4.2 | 7.3 ± 2.1 |

## 72 MB: plans (low -> high KV share) ['P72_K2u0', 'P72_K2u4', 'P72_K2u8']

best single plan over all items: P72_K2u4 (72.9)

| bin | n | P72_K2u0 | P72_K2u4 | P72_K2u8 | best in bin | best - best-single (pt ± paired SE) |
|---|---|---|---|---|---|---|
| <4K | 39 | 93.6 (-2.6±3.2) | 96.2 | 94.9 (-1.3±2.9) | P72_K2u4 | +0.0 ± 0.0 |
| 4-8K | 92 | 77.7 (-4.9±3.0) | 82.6 | 79.3 (-3.3±2.9) | P72_K2u4 | +0.0 ± 0.0 |
| 8-16K | 109 | 39.9 (-16.5±3.7) | 56.4 | 41.7 (-14.7±3.9) | P72_K2u4 | +0.0 ± 0.0 |

upper bound of length-dependent choice (per-bin best - best single, in-sample, selection-biased): +0.00 pt; permutation null (bin labels shuffled over items) mean +0.02, 95th pct +0.00; p = 1.000
seed-split cross-validated gain (choose on one seed, score on the other; both directions): +0.00, -0.83 pt
split x bin interaction SS = 5955.2; permutation p = 0.026
contrast P72_K2u8 - P72_K2u0 (high - low KV share) vs log2 ref length: slope -0.10 ± 2.23 pt per doubling; by bin: <4K +1.3±3.4, 4-8K +1.6±3.5, 8-16K +1.8±3.6

## 82 MB: plans (low -> high KV share) ['P82_K2u0', 'P82_K2u8', 'P82_K3u0', 'P82_K3u2']

best single plan over all items: P82_K3u0 (78.5)

| bin | n | P82_K2u0 | P82_K2u8 | P82_K3u0 | P82_K3u2 | best in bin | best - best-single (pt ± paired SE) |
|---|---|---|---|---|---|---|---|
| <4K | 39 | 89.7 (-9.0±3.1) | 92.3 (-6.4±2.7) | 98.7 | 73.1 (-25.6±5.8) | P82_K3u0 | +0.0 ± 0.0 |
| 4-8K | 92 | 77.2 (-10.9±2.8) | 85.9 (-2.2±2.4) | 88.0 | 41.3 (-46.7±4.4) | P82_K3u0 | +0.0 ± 0.0 |
| 8-16K | 109 | 47.2 (-16.1±3.7) | 61.9 (-1.4±3.8) | 63.3 | 13.3 (-50.0±4.0) | P82_K3u0 | +0.0 ± 0.0 |

upper bound of length-dependent choice (per-bin best - best single, in-sample, selection-biased): +0.00 pt; permutation null (bin labels shuffled over items) mean +0.29, 95th pct +1.04; p = 1.000
seed-split cross-validated gain (choose on one seed, score on the other; both directions): +0.00, -1.67 pt
split x bin interaction SS = 15404.3; permutation p = 0.002
contrast P82_K3u2 - P82_K2u0 (high - low KV share) vs log2 ref length: slope -5.46 ± 2.65 pt per doubling; by bin: <4K -16.7±7.2, 4-8K -35.9±4.3, 8-16K -33.9±3.6

## 93 MB: plans (low -> high KV share) ['P93_K2u8', 'P93_K3u0', 'P93_K3u8', 'P93_K3u12']

best single plan over all items: P93_K3u0 (80.8)

| bin | n | P93_K2u8 | P93_K3u0 | P93_K3u8 | P93_K3u12 | best in bin | best - best-single (pt ± paired SE) |
|---|---|---|---|---|---|---|---|
| <4K | 39 | 96.2 (+1.3±2.2) | 94.9 | 97.4 (+2.6±2.6) | 48.7 (-46.2±7.2) | P93_K3u8 | +2.6 ± 2.6 |
| 4-8K | 92 | 88.6 (-2.2±2.2) | 90.8 | 89.7 (-1.1±2.2) | 23.9 (-66.8±4.9) | P93_K3u0 | +0.0 ± 0.0 |
| 8-16K | 109 | 64.7 (-2.8±3.2) | 67.4 | 66.5 (-0.9±3.1) | 7.3 (-60.1±3.8) | P93_K3u0 | +0.0 ± 0.0 |

upper bound of length-dependent choice (per-bin best - best single, in-sample, selection-biased): +0.42 pt; permutation null (bin labels shuffled over items) mean +0.85, 95th pct +1.67; p = 0.854
seed-split cross-validated gain (choose on one seed, score on the other; both directions): -1.67, -2.92 pt
split x bin interaction SS = 7298.7; permutation p = 0.108
contrast P93_K3u12 - P93_K2u8 (high - low KV share) vs log2 ref length: slope -2.20 ± 2.89 pt per doubling; by bin: <4K -47.4±7.3, 4-8K -64.7±4.7, 8-16K -57.3±3.9
