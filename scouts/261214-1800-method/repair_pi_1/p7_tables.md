# E-0118 p7 tables (2026-12-14T06:48:15Z)

tasks: ru_mk3,ru_vt,ru_cwe,ru_qa2,ru_qa1,ru_fwe

### accuracy (%)

| len | M | arm | n | all | mk3 | vt | cwe | qa2 | qa1 | fwe | rows evicting | evicted prompt tokens mean / max | width @P | hit cap | preempted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64k | - | A0 | 300 | 91.2 | 100.0 | 100.0 | 99.2 | 64.0 | 84.0 | 100.0 | 0/300 | 0 / 0 | 16 | 9 | 0 |
| 64k | 448 | PK | 300 | 90.1 | 100.0 | 100.0 | 93.0 | 64.0 | 84.0 | 99.3 | 300/300 | 7,118 / 8,613 | 2 | 26 | 0 |
| 64k | 448 | S20 | 300 | 90.0 | 100.0 | 99.6 | 93.0 | 64.0 | 84.0 | 99.3 | 285/300 | 3,085 / 4,389 | 2 | 20 | 0 |
| 64k | 448 | S30 | 300 | 89.9 | 100.0 | 99.6 | 94.6 | 66.0 | 80.0 | 99.3 | 297/300 | 4,479 / 5,925 | 2 | 20 | 0 |
| 64k | 448 | ALL16 | 300 | 90.6 | 100.0 | 100.0 | 94.0 | 66.0 | 84.0 | 99.3 | 296/300 | 3,981 / 5,413 | 2 | 23 | 0 |
| 64k | 512 | PK | 300 | 90.7 | 100.0 | 100.0 | 96.6 | 64.0 | 84.0 | 99.3 | 0/300 | 0 / 0 | 2 | 20 | 0 |
| 64k | 512 | S20 | 300 | 91.3 | 100.0 | 100.0 | 96.4 | 66.0 | 86.0 | 99.3 | 0/300 | 0 / 0 | 2 | 19 | 0 |
| 64k | 512 | S30 | 300 | 91.2 | 100.0 | 100.0 | 96.0 | 66.0 | 86.0 | 99.3 | 0/300 | 0 / 0 | 2 | 20 | 0 |
| 64k | 512 | ALL16 | 300 | 91.3 | 100.0 | 100.0 | 96.2 | 66.0 | 86.0 | 99.3 | 0/300 | 0 / 0 | 2 | 20 | 0 |
| 128k | - | A0 | 300 | 87.6 | 100.0 | 100.0 | 98.2 | 52.0 | 82.0 | 93.3 | 0/300 | 0 / 0 | 16 | 8 | 0 |
| 128k | 832 | PK | 300 | 85.4 | 98.0 | 99.6 | 89.6 | 56.0 | 76.0 | 93.3 | 293/300 | 14,102 / 16,758 | 2 | 26 | 0 |
| 128k | 832 | S20 | 300 | 86.3 | 98.0 | 100.0 | 92.2 | 54.0 | 80.0 | 93.3 | 278/300 | 10,613 / 12,637 | 2 | 24 | 0 |
| 128k | 832 | S30 | 300 | 85.3 | 96.0 | 100.0 | 90.4 | 54.0 | 78.0 | 93.3 | 285/300 | 11,753 / 14,058 | 2 | 27 | 0 |
| 128k | 832 | ALL16 | 300 | 85.9 | 98.0 | 100.0 | 87.8 | 54.0 | 82.0 | 93.3 | 281/300 | 11,474 / 13,616 | 2 | 30 | 0 |
| 128k | 1024 | PK | 300 | 85.3 | 98.0 | 100.0 | 92.2 | 52.0 | 76.0 | 93.3 | 0/300 | 0 / 0 | 2 | 28 | 0 |
| 128k | 1024 | S20 | 300 | 85.2 | 98.0 | 100.0 | 92.4 | 52.0 | 76.0 | 92.7 | 0/300 | 0 / 0 | 2,4 | 29 | 0 |
| 128k | 1024 | S30 | 300 | 85.3 | 98.0 | 100.0 | 92.2 | 52.0 | 76.0 | 93.3 | 0/300 | 0 / 0 | 2,4 | 29 | 0 |
| 128k | 1024 | ALL16 | 300 | 85.4 | 98.0 | 100.0 | 93.0 | 52.0 | 76.0 | 93.3 | 0/300 | 0 / 0 | 2,4 | 29 | 0 |

### paired difference arm - PK (pt, SE over items in parentheses)

| len | M | arm | all (SE) | mk3 (SE) | vt (SE) | cwe (SE) | qa2 (SE) | qa1 (SE) | fwe (SE) | items arm>PK / PK>arm |
|---|---|---|---|---|---|---|---|---|---|---|
| 64k | 448 | S20 | -0.1 (0.7) | +0.0 (0.0) | -0.4 (0.4) | +0.0 (1.4) | +0.0 (2.9) | +0.0 (2.9) | +0.0 (0.0) | 8 / 10 |
| 64k | 448 | S30 | -0.1 (0.8) | +0.0 (0.0) | -0.4 (0.4) | +1.6 (1.8) | +2.0 (2.0) | -4.0 (4.0) | +0.0 (0.0) | 11 / 8 |
| 64k | 448 | ALL16 | +0.5 (0.5) | +0.0 (0.0) | +0.0 (0.0) | +1.0 (2.2) | +2.0 (2.0) | +0.0 (0.0) | +0.0 (0.0) | 7 / 6 |
| 64k | 512 | S20 | +0.6 (0.5) | +0.0 (0.0) | +0.0 (0.0) | -0.2 (0.2) | +2.0 (2.0) | +2.0 (2.0) | +0.0 (0.0) | 2 / 1 |
| 64k | 512 | S30 | +0.6 (0.5) | +0.0 (0.0) | +0.0 (0.0) | -0.6 (0.4) | +2.0 (2.0) | +2.0 (2.0) | +0.0 (0.0) | 2 / 2 |
| 64k | 512 | ALL16 | +0.6 (0.5) | +0.0 (0.0) | +0.0 (0.0) | -0.4 (0.3) | +2.0 (2.0) | +2.0 (2.0) | +0.0 (0.0) | 2 / 2 |
| 128k | 832 | S20 | +0.8 (0.9) | +0.0 (0.0) | +0.4 (0.4) | +2.6 (2.0) | -2.0 (2.0) | +4.0 (4.9) | +0.0 (0.0) | 11 / 5 |
| 128k | 832 | S30 | -0.1 (1.0) | -2.0 (2.0) | +0.4 (0.4) | +0.8 (1.6) | -2.0 (2.0) | +2.0 (5.3) | +0.0 (0.0) | 9 / 8 |
| 128k | 832 | ALL16 | +0.4 (1.0) | +0.0 (2.9) | +0.4 (0.4) | -1.8 (1.5) | -2.0 (2.0) | +6.0 (4.4) | +0.0 (0.0) | 9 / 12 |
| 128k | 1024 | S20 | -0.1 (0.2) | +0.0 (0.0) | +0.0 (0.0) | +0.2 (0.9) | +0.0 (0.0) | +0.0 (0.0) | -0.7 (0.7) | 2 / 2 |
| 128k | 1024 | S30 | -0.0 (0.1) | +0.0 (0.0) | +0.0 (0.0) | -0.0 (0.9) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | 1 / 1 |
| 128k | 1024 | ALL16 | +0.1 (0.1) | +0.0 (0.0) | +0.0 (0.0) | +0.8 (0.6) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | 2 / 0 |

### paired difference arm - A0 (pt, SE over items in parentheses)

| len | M | arm | all (SE) | mk3 (SE) | vt (SE) | cwe (SE) | qa2 (SE) | qa1 (SE) | fwe (SE) | items arm>A0 / A0>arm |
|---|---|---|---|---|---|---|---|---|---|---|
| 64k | 448 | PK | -1.1 (0.8) | +0.0 (0.0) | +0.0 (0.0) | -6.2 (2.0) | +0.0 (2.9) | +0.0 (2.9) | -0.7 (0.7) | 3 / 18 |
| 64k | 448 | S20 | -1.2 (0.6) | +0.0 (0.0) | -0.4 (0.4) | -6.2 (1.8) | +0.0 (0.0) | +0.0 (2.9) | -0.7 (0.7) | 1 / 18 |
| 64k | 448 | S30 | -1.3 (0.8) | +0.0 (0.0) | -0.4 (0.4) | -4.6 (1.9) | +2.0 (2.0) | -4.0 (4.0) | -0.7 (0.7) | 3 / 15 |
| 64k | 448 | ALL16 | -0.6 (0.7) | +0.0 (0.0) | +0.0 (0.0) | -5.2 (1.8) | +2.0 (2.0) | +0.0 (2.9) | -0.7 (0.7) | 2 / 16 |
| 64k | 512 | PK | -0.5 (0.5) | +0.0 (0.0) | +0.0 (0.0) | -2.6 (1.1) | +0.0 (0.0) | +0.0 (2.9) | -0.7 (0.7) | 3 / 12 |
| 64k | 512 | S20 | +0.1 (0.5) | +0.0 (0.0) | +0.0 (0.0) | -2.8 (1.1) | +2.0 (2.0) | +2.0 (2.0) | -0.7 (0.7) | 4 / 12 |
| 64k | 512 | S30 | +0.0 (0.5) | +0.0 (0.0) | +0.0 (0.0) | -3.2 (1.2) | +2.0 (2.0) | +2.0 (2.0) | -0.7 (0.7) | 4 / 13 |
| 64k | 512 | ALL16 | +0.1 (0.5) | +0.0 (0.0) | +0.0 (0.0) | -3.0 (1.1) | +2.0 (2.0) | +2.0 (2.0) | -0.7 (0.7) | 4 / 13 |
| 128k | 832 | PK | -2.2 (1.1) | -2.0 (2.0) | -0.4 (0.4) | -8.6 (2.7) | +4.0 (2.8) | -6.0 (4.4) | +0.0 (1.3) | 6 / 22 |
| 128k | 832 | S20 | -1.3 (0.9) | -2.0 (2.0) | +0.0 (0.0) | -6.0 (2.1) | +2.0 (2.0) | -2.0 (3.5) | +0.0 (1.3) | 6 / 18 |
| 128k | 832 | S30 | -2.3 (1.1) | -4.0 (2.8) | +0.0 (0.0) | -7.8 (2.6) | +2.0 (2.0) | -4.0 (4.9) | +0.0 (1.3) | 7 / 23 |
| 128k | 832 | ALL16 | -1.7 (1.0) | -2.0 (2.0) | +0.0 (0.0) | -10.4 (2.9) | +2.0 (2.0) | +0.0 (4.0) | +0.0 (1.3) | 6 / 22 |
| 128k | 1024 | PK | -2.3 (0.9) | -2.0 (2.0) | +0.0 (0.0) | -6.0 (2.4) | +0.0 (0.0) | -6.0 (4.4) | +0.0 (1.3) | 5 / 18 |
| 128k | 1024 | S20 | -2.4 (0.9) | -2.0 (2.0) | +0.0 (0.0) | -5.8 (2.1) | +0.0 (0.0) | -6.0 (4.4) | -0.7 (1.5) | 5 / 20 |
| 128k | 1024 | S30 | -2.3 (0.9) | -2.0 (2.0) | +0.0 (0.0) | -6.0 (2.2) | +0.0 (0.0) | -6.0 (4.4) | +0.0 (1.3) | 5 / 19 |
| 128k | 1024 | ALL16 | -2.2 (0.9) | -2.0 (2.0) | +0.0 (0.0) | -5.2 (2.1) | +0.0 (0.0) | -6.0 (4.4) | +0.0 (1.3) | 5 / 18 |

### token identity (rows whose generated ids equal the reference row)

| len | M | arm | = PK (same M) | = A0 | mk3 =PK | vt =PK | cwe =PK | qa2 =PK | qa1 =PK | fwe =PK |
|---|---|---|---|---|---|---|---|---|---|---|
| 64k | 448 | PK | - / 300 | 211 / 300 | - | - | - | - | - | - |
| 64k | 448 | S20 | 232 / 300 | 218 / 300 | 50 | 48 | 3 | 44 | 37 | 50 |
| 64k | 448 | S30 | 236 / 300 | 211 / 300 | 50 | 47 | 7 | 46 | 36 | 50 |
| 64k | 448 | ALL16 | 237 / 300 | 213 / 300 | 50 | 49 | 4 | 46 | 38 | 50 |
| 64k | 512 | PK | - / 300 | 221 / 300 | - | - | - | - | - | - |
| 64k | 512 | S20 | 281 / 300 | 217 / 300 | 50 | 50 | 38 | 47 | 46 | 50 |
| 64k | 512 | S30 | 287 / 300 | 219 / 300 | 50 | 50 | 41 | 49 | 47 | 50 |
| 64k | 512 | ALL16 | 280 / 300 | 217 / 300 | 50 | 50 | 36 | 46 | 48 | 50 |
| 128k | 832 | PK | - / 300 | 210 / 300 | - | - | - | - | - | - |
| 128k | 832 | S20 | 230 / 300 | 206 / 300 | 50 | 45 | 7 | 43 | 36 | 49 |
| 128k | 832 | S30 | 226 / 300 | 205 / 300 | 49 | 47 | 4 | 45 | 33 | 48 |
| 128k | 832 | ALL16 | 226 / 300 | 202 / 300 | 48 | 44 | 9 | 41 | 35 | 49 |
| 128k | 1024 | PK | - / 300 | 212 / 300 | - | - | - | - | - | - |
| 128k | 1024 | S20 | 278 / 300 | 213 / 300 | 50 | 50 | 35 | 50 | 47 | 46 |
| 128k | 1024 | S30 | 280 / 300 | 212 / 300 | 50 | 50 | 38 | 48 | 46 | 48 |
| 128k | 1024 | ALL16 | 281 / 300 | 213 / 300 | 50 | 50 | 38 | 49 | 47 | 47 |

### timing (per job: wall input tok/s; prefill tok/s = prompt tokens / wall time of the engine steps that ran a prefill; GPU peak above init)

| arm | M | cells | rows | wall s | input tok/s (wall) | prefill tok/s | GPU peak above init (GiB) | GPU |
|---|---|---|---|---|---|---|---|---|
| A0 | - | 128k L128 | 300 | 2275 | 16,886 | 16,922 | 9.3 | NVIDIA B200 |
| A0 | - | 64k L64 | 300 | 617 | 31,194 | 31,355 | 4.7 | NVIDIA B200 |
| PK | 448 | 64k m448L64 | 300 | 734 | 26,241 | 29,581 | 6.3 | NVIDIA B200 |
| PK | 512 | 64k m512L64 | 300 | 681 | 28,292 | 32,058 | 6.3 | NVIDIA B200 |
| PK | 832 | 128k m832L128 | 300 | 2489 | 15,433 | 17,411 | 12.5 | NVIDIA B200 |
| PK | 1024 | 128k m1024L128 | 300 | 2376 | 16,169 | 18,250 | 12.5 | NVIDIA B200 |
| S20 | 448 | 64k m448L64a | 150 | 387 | 25,149 | 29,429 | 6.9 | NVIDIA B200 |
| S20 | 448 | 64k m448L64b | 150 | 364 | 26,190 | 26,480 | 6.8 | NVIDIA B200 |
| S20 | 512 | 64k m512L64a | 150 | 356 | 27,339 | 31,227 | 6.9 | NVIDIA B200 |
| S20 | 512 | 64k m512L64b | 150 | 335 | 28,499 | 28,864 | 6.8 | NVIDIA B200 |
| S20 | 832 | 128k m832L128a | 150 | 1297 | 15,067 | 18,083 | 13.1 | NVIDIA B200 |
| S20 | 832 | 128k m832L128b | 150 | 1199 | 15,739 | 16,026 | 13.1 | NVIDIA B200 |
| S20 | 1024 | 128k m1024L128a | 150 | 1234 | 15,839 | 19,229 | 13.1 | NVIDIA B200 |
| S20 | 1024 | 128k m1024L128b | 150 | 1153 | 16,361 | 16,580 | 13.1 | NVIDIA B200 |
| S30 | 448 | 64k m448L64a | 150 | 390 | 24,897 | 29,157 | 11.2 | NVIDIA B200 |
| S30 | 448 | 64k m448L64b | 150 | 372 | 25,618 | 25,876 | 11.2 | NVIDIA B200 |
| S30 | 512 | 64k m512L64a | 150 | 357 | 27,199 | 32,247 | 11.2 | NVIDIA B200 |
| S30 | 512 | 64k m512L64b | 150 | 338 | 28,213 | 28,542 | 11.2 | NVIDIA B200 |
| S30 | 832 | 128k m832L128a | 150 | 1301 | 15,020 | 17,938 | 17.5 | NVIDIA B200 |
| S30 | 832 | 128k m832L128b | 150 | 1209 | 15,602 | 15,887 | 17.5 | NVIDIA B200 |
| S30 | 1024 | 128k m1024L128a | 150 | 1235 | 15,823 | 19,482 | 17.5 | NVIDIA B200 |
| S30 | 1024 | 128k m1024L128b | 150 | 1149 | 16,424 | 16,726 | 17.5 | NVIDIA B200 |
| ALL16 | 448 | 64k m448L64 | 300 | 744 | 25,890 | 28,873 | 6.3 | NVIDIA B200 |
| ALL16 | 512 | 64k m512L64 | 300 | 682 | 28,235 | 31,936 | 6.3 | NVIDIA B200 |
| ALL16 | 832 | 128k m832L128 | 300 | 2490 | 15,427 | 17,609 | 12.5 | NVIDIA B200 |
| ALL16 | 1024 | 128k m1024L128 | 300 | 2374 | 16,176 | 18,263 | 12.5 | NVIDIA B200 |

### known-answer counters (cmp118p7.py, production)
```
A0_L128: A0 rows 300 preempted 0
A0_L64: A0 rows 300 preempted 0
ALL16_m1024L128: rows 300 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
ALL16_m448L64: rows 300 evicted tokens run-time 1178362 vs ledger sim 1178362 (OK), rows 296 vs 296; check_ok 2368 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 2368 over_rows 0 preempted 0 over_M 0 -> PASS
ALL16_m512L64: rows 300 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
ALL16_m832L128: rows 300 evicted tokens run-time 3224129 vs ledger sim 3224129 (OK), rows 281 vs 281; check_ok 2248 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 2248 over_rows 0 preempted 0 over_M 0 -> PASS
PK_m1024L128: rows 300 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
PK_m448L64: rows 300 evicted tokens run-time 2135307 vs ledger sim 2135307 (OK), rows 300 vs 300; check_ok 2400 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 2400 over_rows 0 preempted 0 over_M 0 -> PASS
PK_m512L64: rows 300 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
PK_m832L128: rows 300 evicted tokens run-time 4131770 vs ledger sim 4131770 (OK), rows 293 vs 293; check_ok 2344 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 2344 over_rows 0 preempted 0 over_M 0 -> PASS
S20_m1024L128a: rows 150 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
S20_m1024L128b: rows 150 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
S20_m448L64a: rows 150 evicted tokens run-time 524575 vs ledger sim 524575 (OK), rows 150 vs 150; check_ok 1200 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 1200 over_rows 0 preempted 0 over_M 0 -> PASS
S20_m448L64b: rows 150 evicted tokens run-time 354637 vs ledger sim 354637 (OK), rows 135 vs 135; check_ok 1080 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 1080 over_rows 0 preempted 0 over_M 0 -> PASS
S20_m512L64a: rows 150 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
S20_m512L64b: rows 150 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
S20_m832L128a: rows 150 evicted tokens run-time 1778869 vs ledger sim 1778869 (OK), rows 150 vs 150; check_ok 1200 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 1200 over_rows 0 preempted 0 over_M 0 -> PASS
S20_m832L128b: rows 150 evicted tokens run-time 1171545 vs ledger sim 1171545 (OK), rows 128 vs 128; check_ok 1024 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 1024 over_rows 0 preempted 0 over_M 0 -> PASS
S30_m1024L128a: rows 150 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
S30_m1024L128b: rows 150 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
S30_m448L64a: rows 150 evicted tokens run-time 754975 vs ledger sim 754975 (OK), rows 150 vs 150; check_ok 1200 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 1200 over_rows 0 preempted 0 over_M 0 -> PASS
S30_m448L64b: rows 150 evicted tokens run-time 575246 vs ledger sim 575246 (OK), rows 147 vs 147; check_ok 1176 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 1176 over_rows 0 preempted 0 over_M 0 -> PASS
S30_m512L64a: rows 150 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
S30_m512L64b: rows 150 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 0 over_rows 0 preempted 0 over_M 0 -> PASS
S30_m832L128a: rows 150 evicted tokens run-time 1992019 vs ledger sim 1992019 (OK), rows 150 vs 150; check_ok 1200 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 1200 over_rows 0 preempted 0 over_M 0 -> PASS
S30_m832L128b: rows 150 evicted tokens run-time 1357497 vs ledger sim 1357497 (OK), rows 135 vs 135; check_ok 1080 fail 0 slot_mismatch 0 ring_zero 0 ring_ok 1080 over_rows 0 preempted 0 over_M 0 -> PASS
ALL PASS
```
