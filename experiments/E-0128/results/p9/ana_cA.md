# p9 (c): joint length schedule vs fixed-split families at matched memory (chunked stride-128 JSD x1e-3, original bf16 teacher, no cap / eviction)

excess = JSD_L - W4-only floor; gap = best comparator - schedule (positive = schedule better), paired SE over traces; "over" = schedule bytes at L exceed its budget M (no feasible plan)


## L = 2K (n = 40 traces)

| budget M MB | schedule (bytes MB) excess | best static joint9 (excess) | best comparator family (plan, bytes MB, excess) | gap sched vs best fixed-split (+-SE) | gap sched vs best joint8/9 static | other families best |
|---|---|---|---|---|---|---|
| 40 | S_AM40 (40.0) 0.193 | ST9A_L2K_M40 (40.0) 0.190 | ST_K4_u2 (38.5) 6.354 | +6.161 ± 0.230 | -0.003 ± 0.003 | stateonly: ST_K4_u2 (38.5) 6.354 |
| 60 | S_AM60 (60.0) 0.081 | ST9_L2K_M130 (55.2) 0.053 | ST_K4_S20 (52.7) 0.052 | -0.029 ± 0.007 | -0.028 ± 0.006 | stateonly: ST_K4_S20 (52.7) 0.052; gga: GGA_K3_S20 (48.5) 0.300 |
| 90 | S_AM90 (80.9) 0.059 | ST9_L2K_M130 (55.2) 0.053 | PK@96 (80.9) 0.001 | -0.058 ± 0.010 | -0.006 ± 0.006 | kvonly: KV_K4V4 (80.9) 0.060; stateonly: ST_K4_S20 (52.7) 0.052; gga: GGA_K3_S20 (48.5) 0.300; pmkvq: PK@96 (80.9) 0.001 |
| 130 | S_AM130 (80.9) 0.060 | ST9_L2K_M130 (55.2) 0.053 | PK@128 (121.8) 0.000 | -0.060 ± 0.010 | -0.007 ± 0.006 | kvonly: KV_K4V4 (80.9) 0.060; stateonly: ST_K4_S20 (52.7) 0.052; gga: GGA_K3_S20 (48.5) 0.300; pmkvq: PK@128 (121.8) 0.000 |
| 200 | S_AM200 (80.9) 0.060 | ST9_L2K_M130 (55.2) 0.053 | PK@128 (121.8) 0.000 | -0.060 ± 0.010 | -0.007 ± 0.006 | kvonly: KV_K4V4 (80.9) 0.060; stateonly: ST_K4_S20 (52.7) 0.052; gga: GGA_K3_S20 (48.5) 0.300; pmkvq: PK@128 (121.8) 0.000 |

## L = 4K (n = 40 traces)

| budget M MB | schedule (bytes MB) excess | best static joint9 (excess) | best comparator family (plan, bytes MB, excess) | gap sched vs best fixed-split (+-SE) | gap sched vs best joint8/9 static | other families best |
|---|---|---|---|---|---|---|
| 40 | S_AM40 (40.0) 2.261 | ST9A_L4K_M40 (40.0) 4.939 | - | - | +2.678 ± 0.106 |  |
| 60 | S_AM60 (57.8) 0.211 | ST9_L4K_M60 (60.0) 0.117 | ST_K4_u4 (58.8) 0.719 | +0.507 ± 0.040 | -0.094 ± 0.013 | stateonly: ST_K4_u4 (58.8) 0.719 |
| 90 | S_AM90 (90.0) 0.107 | ST9_L2K_M130 (73.1) 0.067 | ST_K4_u8 (65.1) 0.064 | -0.043 ± 0.007 | -0.040 ± 0.007 | kvonly: KV_K3V2 (86.1) 1.168; stateonly: ST_K4_u8 (65.1) 0.064; gga: GGA_K3_S20 (62.1) 0.318; pmkvq: PK@96 (81.9) 0.245 |
| 130 | S_AM130 (98.7) 0.070 | ST9_L2K_M130 (73.1) 0.067 | PK@128 (98.7) 0.002 | -0.068 ± 0.009 | -0.003 ± 0.005 | kvonly: KV_K4V4 (98.7) 0.070; stateonly: ST_K4_S40 (90.5) 0.063; gga: GGA_K3_S20 (62.1) 0.318; pmkvq: PK@128 (98.7) 0.002 |
| 200 | S_AM200 (98.7) 0.070 | ST9_L2K_M130 (73.1) 0.067 | PK@192 (188.9) -0.000 | -0.070 ± 0.009 | -0.003 ± 0.005 | kvonly: KV_K4V4 (98.7) 0.070; stateonly: ST_K4_S40 (90.5) 0.063; gga: GGA_K3_S20 (62.1) 0.318; pmkvq: PK@192 (188.9) -0.000 |

## L = 8K (n = 30 traces)

| budget M MB | schedule (bytes MB) excess | best static joint9 (excess) | best comparator family (plan, bytes MB, excess) | gap sched vs best fixed-split (+-SE) | gap sched vs best joint8/9 static | other families best |
|---|---|---|---|---|---|---|
| 40 | S_AM40 (58.9 OVER) 4.295 | - | - | - | - |  |
| 60 | S_AM60 (60.0) 2.733 | ST9_L8K_M60 (60.0) 3.402 | - | - | +0.669 ± 0.214 |  |
| 90 | S_AM90 (89.0) 0.194 | ST9_L8K_M90 (90.0) 0.163 | GGA_K3_S20 (89.4) 0.335 | +0.141 ± 0.016 | -0.031 ± 0.010 | gga: GGA_K3_S20 (89.4) 0.335 |
| 130 | S_AM130 (129.1) 0.094 | ST9_L8K_M130 (107.3) 0.072 | ST_K4_S40 (126.2) 0.066 | -0.028 ± 0.006 | -0.027 ± 0.007 | kvonly: KV_K4V3 (126.0) 0.150; stateonly: ST_K4_S40 (126.2) 0.066; gga: GGA_K3_S20 (89.4) 0.335; pmkvq: PK@128 (100.8) 0.203 |
| 200 | S_AM200 (131.2) 0.080 | ST9A_L2K_M130 (134.3) 0.071 | PK@192 (134.3) 0.003 | -0.077 ± 0.009 | -0.014 ± 0.006 | kvonly: KV_K4V4 (134.3) 0.071; stateonly: ST_K4_S40 (126.2) 0.066; gga: GGA_K3_S20 (89.4) 0.335; pmkvq: PK@192 (134.3) 0.003 |

## L = 16K (n = 20 traces)

| budget M MB | schedule (bytes MB) excess | best static joint9 (excess) | best comparator family (plan, bytes MB, excess) | gap sched vs best fixed-split (+-SE) | gap sched vs best joint8/9 static | other families best |
|---|---|---|---|---|---|---|
| 40 | S_AM40 (96.6 OVER) 5.350 | - | - | - | - |  |
| 60 | S_AM60 (97.7 OVER) 4.153 | - | - | - | - |  |
| 90 | S_AM90 (150.9 OVER) 0.230 | - | - | - | - |  |
| 130 | S_AM130 (130.0) 0.612 | ST9_L16K_M130 (130.0) 0.451 | - | - | -0.161 ± 0.067 |  |
| 200 | S_AM200 (197.3) 0.092 | ST9_L8K_M130 (177.6) 0.078 | PK@192 (138.5) 0.035 | -0.056 ± 0.016 | -0.021 ± 0.006 | kvonly: KV_K4V3 (188.9) 0.138; stateonly: ST_K4_S20 (177.5) 0.071; gga: GGA_K3_ALL16 (150.7) 0.318; pmkvq: PK@192 (138.5) 0.035 |
