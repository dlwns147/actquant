# E-0132 p5 ZebraLogic (fresh 120, seeds 0/1, cap 16,384)

accuracy (%; cell acc / exact), rows = 240 per cell:

| cap | K3-S20 | K3-S30 | KIVI K3-fp32 | GGA+PW K3-ALL16 |
|---|---|---|---|---|
| 96 | 25.7 / 23.3 (n=240) | 24.5 / 22.5 (n=240) | 17.4 / 15.8 (n=240) | 23.9 / 20.4 (n=240) |
| 128 | 35.3 / 33.3 (n=240) | 30.7 / 27.5 (n=240) | 29.4 / 26.7 (n=240) | 29.8 / 26.7 (n=240) |


## paired cell accuracy: ours − baseline, pt ± SE over items (all rows; then by length bin of the KIVI row of the same (item, seed) at the same cap)

| cap | ours − base | all | <4K | 4-8K | 8-16K | capped |
|---|---|---|---|---|---|---|
| 96 | K3-S20 − KIVI K3-fp32 | +8.3 ± 2.4 (120 it) | n/a (0 rows) | +0.0 ± 0.0 (9 rows/6 it) | -25.3 ± 10.0 (35 rows/29 it) | +17.1 ± 3.2 (196 rows/108 it) |
| 96 | K3-S20 − GGA+PW K3-ALL16 | +1.8 ± 2.5 (120 it) | n/a (0 rows) | +0.0 ± 0.0 (9 rows/6 it) | +2.4 ± 7.2 (35 rows/29 it) | +2.3 ± 3.5 (196 rows/108 it) |
| 96 | K3-S30 − KIVI K3-fp32 | +7.1 ± 2.5 (120 it) | n/a (0 rows) | +0.0 ± 0.0 (9 rows/6 it) | -14.9 ± 8.8 (35 rows/29 it) | +12.9 ± 2.8 (196 rows/108 it) |
| 96 | K3-S30 − GGA+PW K3-ALL16 | +0.6 ± 2.3 (120 it) | n/a (0 rows) | +0.0 ± 0.0 (9 rows/6 it) | +12.8 ± 8.4 (35 rows/29 it) | -1.8 ± 3.2 (196 rows/108 it) |
| 128 | K3-S20 − KIVI K3-fp32 | +5.9 ± 2.4 (120 it) | n/a (1 rows) | +0.0 ± 0.0 (14 rows/12 it) | -22.6 ± 7.0 (56 rows/42 it) | +17.6 ± 3.5 (169 rows/94 it) |
| 128 | K3-S20 − GGA+PW K3-ALL16 | +5.5 ± 3.0 (120 it) | n/a (1 rows) | +0.0 ± 0.0 (14 rows/12 it) | +22.6 ± 7.9 (56 rows/42 it) | +0.6 ± 3.7 (169 rows/94 it) |
| 128 | K3-S30 − KIVI K3-fp32 | +1.2 ± 2.8 (120 it) | n/a (1 rows) | -8.3 ± 8.3 (14 rows/12 it) | -32.0 ± 6.8 (56 rows/42 it) | +15.4 ± 3.3 (169 rows/94 it) |
| 128 | K3-S30 − GGA+PW K3-ALL16 | +0.8 ± 2.8 (120 it) | n/a (1 rows) | -8.3 ± 8.3 (14 rows/12 it) | +13.2 ± 7.0 (56 rows/42 it) | -1.6 ± 3.7 (169 rows/94 it) |

## paired exact-solve rate: ours − baseline, pt ± SE over items (all rows; then by length bin of the KIVI row of the same (item, seed) at the same cap)

| cap | ours − base | all | <4K | 4-8K | 8-16K | capped |
|---|---|---|---|---|---|---|
| 96 | K3-S20 − KIVI K3-fp32 | +7.5 ± 2.4 (120 it) | n/a (0 rows) | +0.0 ± 0.0 (9 rows/6 it) | -19.0 ± 11.2 (35 rows/29 it) | +15.3 ± 3.1 (196 rows/108 it) |
| 96 | K3-S20 − GGA+PW K3-ALL16 | +2.9 ± 2.7 (120 it) | n/a (0 rows) | +0.0 ± 0.0 (9 rows/6 it) | +10.3 ± 8.7 (35 rows/29 it) | +1.9 ± 3.3 (196 rows/108 it) |
| 96 | K3-S30 − KIVI K3-fp32 | +6.7 ± 2.4 (120 it) | n/a (0 rows) | +0.0 ± 0.0 (9 rows/6 it) | -8.6 ± 9.3 (35 rows/29 it) | +11.1 ± 2.7 (196 rows/108 it) |
| 96 | K3-S30 − GGA+PW K3-ALL16 | +2.1 ± 2.7 (120 it) | n/a (0 rows) | +0.0 ± 0.0 (9 rows/6 it) | +20.7 ± 10.7 (35 rows/29 it) | -2.3 ± 3.1 (196 rows/108 it) |
| 128 | K3-S20 − KIVI K3-fp32 | +6.7 ± 2.5 (120 it) | n/a (1 rows) | +0.0 ± 0.0 (14 rows/12 it) | -20.2 ± 7.2 (56 rows/42 it) | +17.6 ± 3.5 (169 rows/94 it) |
| 128 | K3-S20 − GGA+PW K3-ALL16 | +6.7 ± 2.9 (120 it) | n/a (1 rows) | +0.0 ± 0.0 (14 rows/12 it) | +25.0 ± 6.9 (56 rows/42 it) | +1.6 ± 3.9 (169 rows/94 it) |
| 128 | K3-S30 − KIVI K3-fp32 | +0.8 ± 2.8 (120 it) | n/a (1 rows) | -8.3 ± 8.3 (14 rows/12 it) | -28.6 ± 7.5 (56 rows/42 it) | +13.8 ± 3.2 (169 rows/94 it) |
| 128 | K3-S30 − GGA+PW K3-ALL16 | +0.8 ± 2.6 (120 it) | n/a (1 rows) | -8.3 ± 8.3 (14 rows/12 it) | +16.7 ± 7.0 (56 rows/42 it) | -2.1 ± 3.8 (169 rows/94 it) |

length distribution (share of rows by generated length, per cell):

| cap | cell | <4K | 4-8K | 8-16K | capped | mean n_gen |
|---|---|---|---|---|---|---|
| 96 | K3-S20 | 0% | 5% | 21% | 75% | 15,052 |
| 96 | K3-S30 | 0% | 5% | 19% | 75% | 15,121 |
| 96 | KIVI K3-fp32 | 0% | 4% | 15% | 82% | 15,507 |
| 96 | GGA+PW K3-ALL16 | 0% | 5% | 19% | 76% | 15,121 |
| 128 | K3-S20 | 0% | 5% | 31% | 65% | 15,004 |
| 128 | K3-S30 | 1% | 5% | 25% | 69% | 14,922 |
| 128 | KIVI K3-fp32 | 0% | 6% | 23% | 70% | 14,851 |
| 128 | GGA+PW K3-ALL16 | 1% | 6% | 23% | 70% | 14,880 |

bytes (ledger_peak = max over rows, evicted = mean max(0, n_in + n_gen − Bb)):

| cap | cell | M B | ledger_peak max B | fits M | mean evicted tok/row | over_rows (log) |
|---|---|---|---|---|---|---|
| 96 | K3-S20 | 96,000,000 | 95,449,760 | yes | 10,745 | (see log) |
| 96 | K3-S30 | 96,000,000 | 95,348,800 | yes | 11,956 | (see log) |
| 96 | KIVI K3-fp32 | 96,000,000 | 95,562,208 | yes | 14,390 | (see log) |
| 96 | GGA+PW K3-ALL16 | 96,000,000 | 95,504,960 | yes | 11,572 | (see log) |
| 128 | K3-S20 | 128,000,000 | 127,996,320 | yes | 7,067 | (see log) |
| 128 | K3-S30 | 128,000,000 | 127,894,432 | yes | 8,139 | (see log) |
| 128 | KIVI K3-fp32 | 128,000,000 | 128,000,000 | yes | 10,082 | (see log) |
| 128 | GGA+PW K3-ALL16 | 128,000,000 | 127,999,968 | yes | 7,766 | (see log) |
