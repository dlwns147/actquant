# p9 (c): joint length schedule vs fixed-split families at matched memory (chunked stride-128 JSD x1e-3, original bf16 teacher, no cap / eviction)

excess = JSD_L - W4-only floor; gap = best comparator - schedule (positive = schedule better), paired SE over traces; "over" = schedule bytes at L exceed its budget M (no feasible plan)


## L = 2K (n = 40 traces)

| budget M MB | schedule (bytes MB) excess | best static joint9 (excess) | best comparator family (plan, bytes MB, excess) | gap sched vs best fixed-split (+-SE) | gap sched vs best joint8/9 static | other families best |
|---|---|---|---|---|---|---|
| 40 | S_M40 (40.0) 0.199 | ST9A_L2K_M40 (40.0) 0.190 | ST_K4_u2 (38.5) 6.354 | +6.155 ± 0.235 | -0.009 ± 0.017 | stateonly: ST_K4_u2 (38.5) 6.354 |
| 60 | S_M60 (55.2) 0.053 | ST9_L2K_M130 (55.2) 0.053 | ST_K4_S20 (52.7) 0.052 | -0.001 ± 0.006 | -0.000 ± 0.000 | stateonly: ST_K4_S20 (52.7) 0.052; gga: GGA_K3_S20 (48.5) 0.300 |
| 90 | S_M90 (55.2) 0.053 | ST9_L2K_M130 (55.2) 0.053 | PK@96 (80.9) 0.001 | -0.052 ± 0.011 | -0.000 ± 0.000 | kvonly: KV_K4V4 (80.9) 0.060; stateonly: ST_K4_S20 (52.7) 0.052; gga: GGA_K3_S20 (48.5) 0.300; pmkvq: PK@96 (80.9) 0.001 |
| 130 | S_M130 (55.2) 0.053 | ST9_L2K_M130 (55.2) 0.053 | PK@128 (121.8) 0.000 | -0.053 ± 0.011 | -0.000 ± 0.000 | kvonly: KV_K4V4 (80.9) 0.060; stateonly: ST_K4_S20 (52.7) 0.052; gga: GGA_K3_S20 (48.5) 0.300; pmkvq: PK@128 (121.8) 0.000 |
| 200 | S_M200 (55.2) 0.053 | ST9_L2K_M130 (55.2) 0.053 | PK@128 (121.8) 0.000 | -0.053 ± 0.011 | -0.000 ± 0.000 | kvonly: KV_K4V4 (80.9) 0.060; stateonly: ST_K4_S20 (52.7) 0.052; gga: GGA_K3_S20 (48.5) 0.300; pmkvq: PK@128 (121.8) 0.000 |

## L = 4K (n = 40 traces)

| budget M MB | schedule (bytes MB) excess | best static joint9 (excess) | best comparator family (plan, bytes MB, excess) | gap sched vs best fixed-split (+-SE) | gap sched vs best joint8/9 static | other families best |
|---|---|---|---|---|---|---|
| 40 | S_M40 (40.0) 2.855 | ST9A_L4K_M40 (40.0) 4.939 | - | - | +2.084 ± 0.113 |  |
| 60 | S_M60 (58.3) 0.146 | ST9_L4K_M60 (60.0) 0.117 | ST_K4_u4 (58.8) 0.719 | +0.573 ± 0.045 | -0.029 ± 0.010 | stateonly: ST_K4_u4 (58.8) 0.719 |
| 90 | S_M90 (63.0) 0.073 | ST9_L2K_M130 (73.1) 0.067 | ST_K4_u8 (65.1) 0.064 | -0.010 ± 0.006 | -0.006 ± 0.003 | kvonly: KV_K3V2 (86.1) 1.168; stateonly: ST_K4_u8 (65.1) 0.064; gga: GGA_K3_S20 (62.1) 0.318; pmkvq: PK@96 (81.9) 0.245 |
| 130 | S_M130 (63.0) 0.073 | ST9_L2K_M130 (73.1) 0.067 | PK@128 (98.7) 0.002 | -0.071 ± 0.009 | -0.006 ± 0.003 | kvonly: KV_K4V4 (98.7) 0.070; stateonly: ST_K4_S40 (90.5) 0.063; gga: GGA_K3_S20 (62.1) 0.318; pmkvq: PK@128 (98.7) 0.002 |
| 200 | S_M200 (63.0) 0.073 | ST9_L2K_M130 (73.1) 0.067 | PK@192 (188.9) -0.000 | -0.073 ± 0.009 | -0.006 ± 0.003 | kvonly: KV_K4V4 (98.7) 0.070; stateonly: ST_K4_S40 (90.5) 0.063; gga: GGA_K3_S20 (62.1) 0.318; pmkvq: PK@192 (188.9) -0.000 |

## L = 8K (n = 30 traces)

| budget M MB | schedule (bytes MB) excess | best static joint9 (excess) | best comparator family (plan, bytes MB, excess) | gap sched vs best fixed-split (+-SE) | gap sched vs best joint8/9 static | other families best |
|---|---|---|---|---|---|---|
| 40 | S_M40 (58.9 OVER) 5.144 | - | - | - | - |  |
| 60 | S_M60 (60.0) 2.527 | ST9_L8K_M60 (60.0) 3.402 | - | - | +0.875 ± 0.229 |  |
| 90 | S_M90 (87.1) 0.195 | ST9_L8K_M90 (90.0) 0.163 | GGA_K3_S20 (89.4) 0.335 | +0.140 ± 0.018 | -0.032 ± 0.012 | gga: GGA_K3_S20 (89.4) 0.335 |
| 130 | S_M130 (94.4) 0.107 | ST9_L8K_M130 (107.3) 0.072 | ST_K4_S40 (126.2) 0.066 | -0.041 ± 0.008 | -0.041 ± 0.008 | kvonly: KV_K4V3 (126.0) 0.150; stateonly: ST_K4_S40 (126.2) 0.066; gga: GGA_K3_S20 (89.4) 0.335; pmkvq: PK@128 (100.8) 0.203 |
| 200 | S_M200 (94.4) 0.107 | ST9A_L2K_M130 (134.3) 0.071 | PK@192 (134.3) 0.003 | -0.104 ± 0.012 | -0.040 ± 0.009 | kvonly: KV_K4V4 (134.3) 0.071; stateonly: ST_K4_S40 (126.2) 0.066; gga: GGA_K3_S20 (89.4) 0.335; pmkvq: PK@192 (134.3) 0.003 |

## L = 16K (n = 20 traces)

| budget M MB | schedule (bytes MB) excess | best static joint9 (excess) | best comparator family (plan, bytes MB, excess) | gap sched vs best fixed-split (+-SE) | gap sched vs best joint8/9 static | other families best |
|---|---|---|---|---|---|---|
| 40 | S_M40 (96.6 OVER) 6.213 | - | - | - | - |  |
| 60 | S_M60 (97.7 OVER) 4.027 | - | - | - | - |  |
| 90 | S_M90 (149.0 OVER) 0.255 | - | - | - | - |  |
| 130 | S_M130 (127.1) 0.531 | ST9_L16K_M130 (130.0) 0.451 | - | - | -0.080 ± 0.054 |  |
| 200 | S_M200 (160.1) 0.135 | ST9_L8K_M130 (177.6) 0.078 | PK@192 (138.5) 0.035 | -0.099 ± 0.020 | -0.064 ± 0.010 | kvonly: KV_K4V3 (188.9) 0.138; stateonly: ST_K4_S20 (177.5) 0.071; gga: GGA_K3_ALL16 (150.7) 0.318; pmkvq: PK@192 (138.5) 0.035 |
