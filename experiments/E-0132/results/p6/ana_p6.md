### uncapped arms (fresh 120 x seed 0,1, cap 16384, no eviction)

| arm | rows | acc % | hit_cap % | preempted rows |
|---|---|---|---|---|
| (a) bf16 KV + fp32 state | 240 | 80.8 | 18.3 | 0 |
| (b) K3 KV + fp32 state | 240 | 79.6 | 19.6 | 0 |
| (c) K3 KV + S30 | 240 | 80.4 | 17.9 | 0 |
| (d) bf16 KV + S30 | 240 | 78.3 | 20.8 | 0 |

### capped cells (p3/p4, same fresh rows)

| cell | 96 MB acc % | 128 MB acc % |
|---|---|---|
| K3-S30 | 74.6 | 77.9 |
| K3-S20 | 75.4 | 78.3 |
| KIVI (K3-fp32) | 69.2 | 78.3 |
| GGA+PW (K3-ALL16) | 73.8 | 75.0 |

### ceiling arm − capped cell (pt ± paired SE over items)

| arm | cell | cap 96 | cap 128 |
|---|---|---|---|
| (a) bf16 KV + fp32 state | K3-S30 | +6.2 ± 2.9 (120 items, 240 pairs) | +2.9 ± 2.5 (120 items, 240 pairs) |
| (a) bf16 KV + fp32 state | K3-S20 | +5.4 ± 2.7 (120 items, 240 pairs) | +2.5 ± 2.3 (120 items, 240 pairs) |
| (a) bf16 KV + fp32 state | KIVI (K3-fp32) | +11.7 ± 3.1 (120 items, 240 pairs) | +2.5 ± 2.5 (120 items, 240 pairs) |
| (a) bf16 KV + fp32 state | GGA+PW (K3-ALL16) | +7.1 ± 2.7 (120 items, 240 pairs) | +5.8 ± 2.8 (120 items, 240 pairs) |
| (b) K3 KV + fp32 state | K3-S30 | +5.0 ± 2.7 (120 items, 240 pairs) | +1.7 ± 2.6 (120 items, 240 pairs) |
| (b) K3 KV + fp32 state | K3-S20 | +4.2 ± 2.3 (120 items, 240 pairs) | +1.2 ± 2.2 (120 items, 240 pairs) |
| (b) K3 KV + fp32 state | KIVI (K3-fp32) | +10.4 ± 2.6 (120 items, 240 pairs) | +1.2 ± 1.7 (120 items, 240 pairs) |
| (b) K3 KV + fp32 state | GGA+PW (K3-ALL16) | +5.8 ± 2.7 (120 items, 240 pairs) | +4.6 ± 2.7 (120 items, 240 pairs) |
| (c) K3 KV + S30 | K3-S30 | +5.8 ± 2.1 (120 items, 240 pairs) | +2.5 ± 1.7 (120 items, 240 pairs) |
| (c) K3 KV + S30 | K3-S20 | +5.0 ± 2.4 (120 items, 240 pairs) | +2.1 ± 2.5 (120 items, 240 pairs) |
| (c) K3 KV + S30 | KIVI (K3-fp32) | +11.2 ± 2.9 (120 items, 240 pairs) | +2.1 ± 2.4 (120 items, 240 pairs) |
| (c) K3 KV + S30 | GGA+PW (K3-ALL16) | +6.7 ± 2.4 (120 items, 240 pairs) | +5.4 ± 2.4 (120 items, 240 pairs) |
| (d) bf16 KV + S30 | K3-S30 | +3.8 ± 2.6 (120 items, 240 pairs) | +0.4 ± 2.4 (120 items, 240 pairs) |
| (d) bf16 KV + S30 | K3-S20 | +2.9 ± 2.2 (120 items, 240 pairs) | +0.0 ± 2.6 (120 items, 240 pairs) |
| (d) bf16 KV + S30 | KIVI (K3-fp32) | +9.2 ± 2.8 (120 items, 240 pairs) | +0.0 ± 2.6 (120 items, 240 pairs) |
| (d) bf16 KV + S30 | GGA+PW (K3-ALL16) | +4.6 ± 2.6 (120 items, 240 pairs) | +3.3 ± 2.6 (120 items, 240 pairs) |

### contrasts between measured arms (descriptive; not an additive model)

| contrast | pt ± SE |
|---|---|
| (i) model ceiling (a) − GGA+PW@96 | +7.1 ± 2.7 (120 items, 240 pairs) |
| (i) model ceiling (a) − GGA+PW@128 | +5.8 ± 2.8 (120 items, 240 pairs) |
| (ii) KV-quant loss a − b (fp32 state) | +1.2 ± 2.5 (120 items, 240 pairs) |
| (ii) KV-quant loss d − c (S30) | -2.1 ± 2.3 (120 items, 240 pairs) |
| (iii) state-quant loss a − d (bf16 KV) | +2.5 ± 2.9 (120 items, 240 pairs) |
| (iii) state-quant loss b − c (K3 KV) | -0.8 ± 2.8 (120 items, 240 pairs) |
| (iv) cap/eviction loss c − K3-S30@96 | +5.8 ± 2.1 (120 items, 240 pairs) |
| (iv) cap/eviction loss c − K3-S30@128 | +2.5 ± 1.7 (120 items, 240 pairs) |

### timing

- BF16FP: 11.3 min engine time (sum of seeds)
- BF16S30: 12.9 min engine time (sum of seeds)
- K3FP: 12.4 min engine time (sum of seeds)
- K3S30: 13.5 min engine time (sum of seeds)
