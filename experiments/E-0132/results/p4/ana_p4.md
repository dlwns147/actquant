### cap 96 MB

| cell | fresh rows | fresh acc % | dev rows | dev acc % | pooled acc % |
|---|---|---|---|---|---|
| K3-LS20 | 240 | 75.4 | 360 | 78.9 | 77.5 |
| K3-S20 | 240 | 75.4 | 360 | 75.8 | 75.7 |
| K3-S30 | 240 | 74.6 | 360 | 78.1 | 76.7 |
| K3-fp32 (=KIVI3+fp32 state) | 240 | 69.2 | 360 | 70.8 | 70.2 |
| K3-ALL16 (GGA+PW fp16 state) | 240 | 73.8 | 0 | nan | 73.8 |
| PK-fp32 (PM-KVQ) | 240 | 52.9 | 0 | nan | 52.9 |

| ours − baseline | fresh pt ± SE (items) | pooled pt ± SE (items) |
|---|---|---|
| K3-S20 − fp32 | +6.2 ± 2.5 (120 items) | +5.6 ± 1.7 (240 items) |
| K3-S20 − ALL16 | +1.7 ± 2.6 (120 items) | n/a (no dev row for baseline) |
| K3-S20 − PK | +22.5 ± 3.2 (120 items) | n/a (no dev row for baseline) |
| K3-S30 − fp32 | +5.4 ± 2.5 (120 items) | +6.3 ± 1.7 (240 items) |
| K3-S30 − ALL16 | +0.8 ± 2.6 (120 items) | n/a (no dev row for baseline) |
| K3-S30 − PK | +21.7 ± 3.3 (120 items) | n/a (no dev row for baseline) |
| K3-LS20 − fp32 | +6.2 ± 2.3 (120 items) | +7.2 ± 1.5 (240 items) |
| K3-LS20 − ALL16 | +1.7 ± 2.8 (120 items) | n/a (no dev row for baseline) |
| K3-LS20 − PK | +22.5 ± 3.4 (120 items) | n/a (no dev row for baseline) |

bytes (fresh run; fixed = state + codec scratch + conv; ledger_peak = max over rows):

| cell | M B | fixed (state) B | KV budget B | ledger_peak max B | fits M | mean evicted tok/row | cap-hit % |
|---|---|---|---|---|---|---|---|
| K3-S20 | 96,000,000 | n/a | n/a | 95,475,968 | yes | 3,417 | 23.3 |
| K3-S30 | 96,000,000 | n/a | n/a | 95,374,112 | yes | 4,124 | 24.2 |
| K3-fp32 | 96,000,000 | n/a | n/a | 95,587,520 | yes | 5,931 | 30.0 |
| K3-ALL16 | 96,000,000 | 30,130,272 | 62,724,000 | 95,530,272 | yes | 4,071 | 25.4 |
| PK-fp32 | 96,000,000 | 51,511,296 | 41,342,976 | 95,726,784 | yes | 6,129 | 47.1 |

### cap 128 MB

| cell | fresh rows | fresh acc % | dev rows | dev acc % | pooled acc % |
|---|---|---|---|---|---|
| K3-LS20 | 240 | 77.9 | 360 | 82.2 | 80.5 |
| K3-S20 | 240 | 78.3 | 360 | 78.3 | 78.3 |
| K3-S30 | 240 | 77.9 | 360 | 78.6 | 78.3 |
| K3-fp32 (=KIVI3+fp32 state) | 240 | 78.3 | 360 | 81.4 | 80.2 |
| K3-ALL16 (GGA+PW fp16 state) | 240 | 75.0 | 0 | nan | 75.0 |
| PK-fp32 (PM-KVQ) | 240 | 70.8 | 360 | 69.4 | 70.0 |

| ours − baseline | fresh pt ± SE (items) | pooled pt ± SE (items) |
|---|---|---|
| K3-S20 − fp32 | +0.0 ± 2.1 (120 items) | -1.5 ± 1.5 (240 items) |
| K3-S20 − ALL16 | +3.3 ± 2.6 (120 items) | n/a (no dev row for baseline) |
| K3-S20 − PK | +7.5 ± 2.8 (120 items) | +8.2 ± 1.9 (240 items) |
| K3-S30 − fp32 | -0.4 ± 2.3 (120 items) | -1.6 ± 1.5 (240 items) |
| K3-S30 − ALL16 | +2.9 ± 2.4 (120 items) | n/a (no dev row for baseline) |
| K3-S30 − PK | +7.1 ± 2.5 (120 items) | +8.1 ± 1.6 (240 items) |
| K3-LS20 − fp32 | -0.4 ± 1.5 (120 items) | +0.2 ± 1.0 (240 items) |
| K3-LS20 − ALL16 | +2.9 ± 2.5 (120 items) | n/a (no dev row for baseline) |
| K3-LS20 − PK | +7.1 ± 2.7 (120 items) | +9.9 ± 1.8 (240 items) |

bytes (fresh run; fixed = state + codec scratch + conv; ledger_peak = max over rows):

| cell | M B | fixed (state) B | KV budget B | ledger_peak max B | fits M | mean evicted tok/row | cap-hit % |
|---|---|---|---|---|---|---|---|
| K3-S20 | 128,000,000 | n/a | n/a | 128,000,000 | yes | 1,790 | 21.2 |
| K3-S30 | 128,000,000 | n/a | n/a | 127,920,928 | yes | 2,069 | 20.8 |
| K3-fp32 | 128,000,000 | n/a | n/a | 127,999,968 | yes | 2,947 | 20.8 |
| K3-ALL16 | 128,000,000 | 30,130,272 | 94,724,000 | 128,000,000 | yes | 2,140 | 24.2 |
| PK-fp32 | 128,000,000 | 51,511,296 | 73,342,976 | 127,552,704 | yes | 2,292 | 28.3 |

