### cap 96 MB: ladder 70.0 % (360 rows), mean n_gen 9031, hit_cap 29.4 %
| cell | rows | acc % | LAD − cell (pt ± SE) | paired rows / items |
|---|---|---|---|---|
| K3-LS20 | 360 | 78.9 | -8.9 ± 2.4 | 360 / 120 |
| K3-S20 | 360 | 75.8 | -5.8 ± 2.0 | 360 / 120 |
| K3-S30 | 360 | 78.1 | -8.1 ± 2.2 | 360 / 120 |
| K3-fp32 | 360 | 70.8 | -0.8 ± 2.2 | 360 / 120 |
| p3h DP pick | 360 | 75.6 | -5.6 ± 2.1 | 360 / 120 |

### cap 128 MB: ladder 78.6 % (360 rows), mean n_gen 8741, hit_cap 20.6 %
| cell | rows | acc % | LAD − cell (pt ± SE) | paired rows / items |
|---|---|---|---|---|
| K3-LS20 | 360 | 82.2 | -3.6 ± 1.8 | 360 / 120 |
| K3-S20 | 360 | 78.3 | +0.3 ± 2.1 | 360 / 120 |
| K3-S30 | 360 | 78.6 | +0.0 ± 1.9 | 360 / 120 |
| K3-fp32 | 360 | 81.4 | -2.8 ± 1.9 | 360 / 120 |
| p3h DP pick | 360 | 80.0 | -1.4 ± 2.3 | 360 / 120 |

cap 96: LAD − LS20 = -8.9 ± 2.4 (>= −1 SE: False); best static = K3-S30 (78.1 %), LAD − best static = -8.1 (>= +3: False)
cap 128: LAD − LS20 = -3.6 ± 1.8 (>= −1 SE: False); best static = K3-fp32 (81.4 %), LAD − best static = -2.8 (>= +3: False)

DECISION (exploratory): record only (both caps pass: False)
