### cap 96 MB

| arm | fresh rows | fresh acc % | dev rows | dev acc % | pooled acc % |
|---|---|---|---|---|---|
| K3-LS20 | 240 | 75.4 | 360 | 78.9 | 77.5 |
| K3-LS30 | 240 | 73.3 | 0 | nan | 73.3 |
| K3-S20 | 240 | 75.4 | 360 | 75.8 | 75.7 |
| K3-S30 | 240 | 74.6 | 360 | 78.1 | 76.7 |
| K3-fp32 | 240 | 69.2 | 360 | 70.8 | 70.2 |

best static (pooled acc): K3-S30 76.7 %

| LS arm − cell | fresh pt ± SE (items) | pooled pt ± SE (items) |
|---|---|---|
| LS20 − S20 | +0.0 ± 2.4 (120 items) | +1.5 ± 1.6 (240 items) |
| LS20 − S30 | +0.8 ± 2.5 (120 items) | +0.8 ± 1.6 (240 items) |
| LS20 − fp32 | +6.2 ± 2.3 (120 items) | +7.2 ± 1.5 (240 items) |
| LS30 − S20 | -2.1 ± 2.5 (120 items) | n/a (no dev row) |
| LS30 − S30 | -1.2 ± 2.5 (120 items) | n/a (no dev row) |
| LS30 − fp32 | +4.2 ± 2.3 (120 items) | n/a (no dev row) |

### cap 128 MB

| arm | fresh rows | fresh acc % | dev rows | dev acc % | pooled acc % |
|---|---|---|---|---|---|
| K3-LS20 | 240 | 77.9 | 360 | 82.2 | 80.5 |
| K3-S20 | 240 | 78.3 | 360 | 78.3 | 78.3 |
| K3-S30 | 240 | 77.9 | 360 | 78.6 | 78.3 |
| K3-fp32 | 240 | 78.3 | 360 | 81.4 | 80.2 |

best static (pooled acc): K3-fp32 80.2 %

| LS arm − cell | fresh pt ± SE (items) | pooled pt ± SE (items) |
|---|---|---|
| LS20 − S20 | -0.4 ± 2.3 (120 items) | +1.7 ± 1.6 (240 items) |
| LS20 − S30 | +0.0 ± 2.4 (120 items) | +1.8 ± 1.5 (240 items) |
| LS20 − fp32 | -0.4 ± 1.5 (120 items) | +0.2 ± 1.0 (240 items) |

Decision inputs: cap 96 LS20 vs best static: +0.8 ± 1.6 pt (z=0.51, pooled); cap 96 LS30 vs best static: -1.2 ± 2.5 pt (z=-0.49, fresh only); cap 128 LS20 vs best static: +0.2 ± 1.0 pt (z=0.20, pooled)
**NO GO**
