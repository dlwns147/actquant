# E-0118 p4 tables (ana118p4.py, 2026-12-13T23:12:38Z)

### accuracy (%) per arm x cap x length x task (n = 50 per task)

| len | M (MB) | arm | all (n) | mk3 | vt | cwe | qa2 | rows evicting | prompt tokens evicted (mean / max) | width @P | hit cap | preempted | over M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8k | 128 | PK | 92.8 (200) | 100.0 | 100.0 | 99.2 | 72.0 | 0/200 | 0 / 0 | 2,4 | 5 | 0 | 0 |
| 8k | 128 | S-9 | 93.0 (200) | 100.0 | 100.0 | 99.8 | 72.0 | 0/200 | 0 / 0 | 4,8 | 3 | 0 | 0 |
| 8k | 128 | S20 | 93.0 (200) | 100.0 | 100.0 | 99.8 | 72.0 | 0/200 | 0 / 0 | 4 | 3 | 0 | 0 |
| 8k | 128 | S30 | 93.0 (200) | 100.0 | 100.0 | 99.8 | 72.0 | 0/200 | 0 / 0 | 4 | 3 | 0 | 0 |
| 8k | 128 | ALL16 | 93.0 (200) | 100.0 | 100.0 | 99.8 | 72.0 | 0/200 | 0 / 0 | 4 | 3 | 0 | 0 |
| 8k | 384 | PK | 92.9 (200) | 100.0 | 100.0 | 99.6 | 72.0 | 0/200 | 0 / 0 | 16 | 4 | 0 | 0 |
| 8k | 384 | S-9 | 92.9 (200) | 100.0 | 100.0 | 99.6 | 72.0 | 0/200 | 0 / 0 | 16 | 4 | 0 | 0 |
| 8k | 384 | S20 | 93.0 (200) | 100.0 | 100.0 | 100.0 | 72.0 | 0/200 | 0 / 0 | 16 | 3 | 0 | 0 |
| 8k | 384 | S30 | 93.0 (200) | 100.0 | 100.0 | 100.0 | 72.0 | 0/200 | 0 / 0 | 16 | 3 | 0 | 0 |
| 8k | 384 | ALL16 | 92.8 (200) | 100.0 | 100.0 | 99.4 | 72.0 | 0/200 | 0 / 0 | 16 | 4 | 0 | 0 |
| 16k | 160 | PK | 89.8 (200) | 100.0 | 100.0 | 97.0 | 62.0 | 194/200 | 1,617 / 2,140 | 2 | 12 | 0 | 0 |
| 16k | 160 | S-9 | 89.7 (200) | 100.0 | 100.0 | 96.6 | 62.0 | 0/200 | 0 / 0 | 2,4 | 10 | 0 | 0 |
| 16k | 160 | S20 | 89.8 (200) | 100.0 | 100.0 | 97.2 | 62.0 | 0/200 | 0 / 0 | 2,4 | 10 | 0 | 0 |
| 16k | 160 | S30 | 89.8 (200) | 100.0 | 100.0 | 97.2 | 62.0 | 0/200 | 0 / 0 | 2 | 10 | 0 | 0 |
| 16k | 160 | ALL16 | 89.8 (200) | 100.0 | 100.0 | 97.4 | 62.0 | 0/200 | 0 / 0 | 2,4 | 10 | 0 | 0 |
| 16k | 256 | PK | 90.5 (200) | 100.0 | 100.0 | 99.8 | 62.0 | 0/200 | 0 / 0 | 4 | 4 | 0 | 0 |
| 16k | 256 | S-9 | 90.5 (200) | 100.0 | 100.0 | 100.0 | 62.0 | 0/200 | 0 / 0 | 4,8 | 3 | 0 | 0 |
| 16k | 256 | S20 | 90.4 (200) | 100.0 | 100.0 | 99.6 | 62.0 | 0/200 | 0 / 0 | 4 | 4 | 0 | 0 |
| 16k | 256 | S30 | 90.5 (200) | 100.0 | 100.0 | 99.8 | 62.0 | 0/200 | 0 / 0 | 4 | 4 | 0 | 0 |
| 16k | 256 | ALL16 | 90.5 (200) | 100.0 | 100.0 | 99.8 | 62.0 | 0/200 | 0 / 0 | 4 | 4 | 0 | 0 |
| 32k | 256 | PK | 90.0 (200) | 100.0 | 99.6 | 96.4 | 64.0 | 199/200 | 3,373 / 4,230 | 2 | 16 | 0 | 0 |
| 32k | 256 | S-9 | 90.0 (200) | 100.0 | 100.0 | 95.8 | 64.0 | 0/200 | 0 / 0 | 2 | 16 | 0 | 0 |
| 32k | 256 | S20 | 90.2 (200) | 100.0 | 100.0 | 94.8 | 66.0 | 0/200 | 0 / 0 | 2 | 16 | 0 | 0 |
| 32k | 256 | S30 | 89.8 (200) | 100.0 | 100.0 | 95.4 | 64.0 | 137/200 | 797 / 1,542 | 2 | 16 | 0 | 0 |
| 32k | 256 | ALL16 | 90.2 (200) | 100.0 | 100.0 | 96.8 | 64.0 | 121/200 | 462 / 1,030 | 2 | 15 | 0 | 0 |
| 32k | 384 | PK | 90.8 (200) | 100.0 | 100.0 | 99.4 | 64.0 | 0/200 | 0 / 0 | 4 | 9 | 0 | 0 |
| 32k | 384 | S-9 | 90.8 (200) | 100.0 | 100.0 | 99.4 | 64.0 | 0/200 | 0 / 0 | 4 | 10 | 0 | 0 |
| 32k | 384 | S20 | 90.8 (200) | 100.0 | 100.0 | 99.4 | 64.0 | 0/200 | 0 / 0 | 4 | 8 | 0 | 0 |
| 32k | 384 | S30 | 90.8 (200) | 100.0 | 100.0 | 99.4 | 64.0 | 0/200 | 0 / 0 | 4 | 9 | 0 | 0 |
| 32k | 384 | ALL16 | 90.8 (200) | 100.0 | 100.0 | 99.4 | 64.0 | 0/200 | 0 / 0 | 4 | 9 | 0 | 0 |

### paired difference arm - PK (pt; SE over instances in parentheses; same cap, same instance)

| len | M (MB) | arm - PK | all | mk3 | vt | cwe | qa2 | arm only / PK only |
|---|---|---|---|---|---|---|---|---|
| 8k | 128 | S-9 - PK | +0.1 (0.1) | +0.0 (0.0) | +0.0 (0.0) | +0.6 (0.5) | +0.0 (0.0) | 3 / 1 |
| 8k | 128 | S20 - PK | +0.1 (0.1) | +0.0 (0.0) | +0.0 (0.0) | +0.6 (0.5) | +0.0 (0.0) | 3 / 1 |
| 8k | 128 | S30 - PK | +0.1 (0.1) | +0.0 (0.0) | +0.0 (0.0) | +0.6 (0.5) | +0.0 (0.0) | 3 / 1 |
| 8k | 128 | ALL16 - PK | +0.1 (0.1) | +0.0 (0.0) | +0.0 (0.0) | +0.6 (0.5) | +0.0 (0.0) | 3 / 1 |
| 8k | 384 | S-9 - PK | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | 0 / 0 |
| 8k | 384 | S20 - PK | +0.1 (0.1) | +0.0 (0.0) | +0.0 (0.0) | +0.4 (0.4) | +0.0 (0.0) | 1 / 0 |
| 8k | 384 | S30 - PK | +0.1 (0.1) | +0.0 (0.0) | +0.0 (0.0) | +0.4 (0.4) | +0.0 (0.0) | 1 / 0 |
| 8k | 384 | ALL16 - PK | -0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | -0.2 (0.2) | +0.0 (0.0) | 0 / 1 |
| 16k | 160 | S-9 - PK | -0.1 (0.3) | +0.0 (0.0) | +0.0 (0.0) | -0.4 (1.3) | +0.0 (0.0) | 4 / 2 |
| 16k | 160 | S20 - PK | +0.0 (0.2) | +0.0 (0.0) | +0.0 (0.0) | +0.2 (0.6) | +0.0 (0.0) | 4 / 2 |
| 16k | 160 | S30 - PK | +0.0 (0.2) | +0.0 (0.0) | +0.0 (0.0) | +0.2 (0.6) | +0.0 (0.0) | 4 / 2 |
| 16k | 160 | ALL16 - PK | +0.1 (0.2) | +0.0 (0.0) | +0.0 (0.0) | +0.4 (0.7) | +0.0 (0.0) | 4 / 2 |
| 16k | 256 | S-9 - PK | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.2 (0.2) | +0.0 (0.0) | 1 / 0 |
| 16k | 256 | S20 - PK | -0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | -0.2 (0.2) | +0.0 (0.0) | 0 / 1 |
| 16k | 256 | S30 - PK | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | 0 / 0 |
| 16k | 256 | ALL16 - PK | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | 0 / 0 |
| 32k | 256 | S-9 - PK | -0.1 (0.3) | +0.0 (0.0) | +0.4 (0.4) | -0.6 (1.1) | +0.0 (0.0) | 3 / 3 |
| 32k | 256 | S20 - PK | +0.2 (0.6) | +0.0 (0.0) | +0.4 (0.4) | -1.6 (1.3) | +2.0 (2.0) | 4 / 3 |
| 32k | 256 | S30 - PK | -0.1 (0.2) | +0.0 (0.0) | +0.4 (0.4) | -1.0 (0.8) | +0.0 (0.0) | 1 / 2 |
| 32k | 256 | ALL16 - PK | +0.2 (0.3) | +0.0 (0.0) | +0.4 (0.4) | +0.4 (1.0) | +0.0 (0.0) | 6 / 1 |
| 32k | 384 | S-9 - PK | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | 0 / 0 |
| 32k | 384 | S20 - PK | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | 0 / 0 |
| 32k | 384 | S30 - PK | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | 0 / 0 |
| 32k | 384 | ALL16 - PK | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | +0.0 (0.0) | 0 / 0 |

### throughput per job (wall-clock from the first engine step; RTX PRO 6000)

| arm | M (MB) | cells | rows | sec | input tok/s | gen tok/s | evicted tokens (run-time counter) |
|---|---|---|---|---|---|---|---|
| ALL16 | 128 | 8k | 200 | 55 | 28,125 | 97.5 | 0 |
| ALL16 | 160 | 16k | 200 | 120 | 26,379 | 47.2 | 0 |
| ALL16 | 256 | 16k,32k | 400 | 418 | 22,825 | 27.2 | 92,383 |
| ALL16 | 384 | 32k,8k | 400 | 345 | 23,023 | 32.6 | 0 |
| PK | 128 | 8k | 200 | 50 | 31,327 | 111.8 | 0 |
| PK | 160 | 16k | 200 | 126 | 25,187 | 46.0 | 323,428 |
| PK | 256 | 16k,32k | 400 | 414 | 23,038 | 27.9 | 674,502 |
| PK | 384 | 32k,8k | 400 | 338 | 23,492 | 33.2 | 0 |
| S-9 | 128 | 8k | 200 | 55 | 27,991 | 96.8 | 0 |
| S-9 | 160 | 16k | 200 | 121 | 26,206 | 46.8 | 0 |
| S-9 | 256 | 16k,32k | 400 | 411 | 23,226 | 28.0 | 0 |
| S-9 | 384 | 32k,8k | 400 | 345 | 22,989 | 32.5 | 0 |
| S20 | 128 | 8k | 200 | 58 | 26,963 | 93.4 | 0 |
| S20 | 160 | 16k | 200 | 124 | 25,624 | 45.9 | 0 |
| S20 | 256 | 16k | 200 | 122 | 25,907 | 43.6 | 0 |
| S20 | 256 | 32k | 200 | 297 | 21,514 | 20.9 | 0 |
| S20 | 384 | 32k | 200 | 299 | 21,381 | 19.4 | 0 |
| S20 | 384 | 8k | 200 | 56 | 27,764 | 96.2 | 0 |
| S30 | 128 | 8k | 200 | 60 | 25,947 | 89.9 | 0 |
| S30 | 160 | 16k | 200 | 125 | 25,300 | 45.3 | 0 |
| S30 | 256 | 16k | 200 | 124 | 25,578 | 43.1 | 0 |
| S30 | 256 | 32k | 200 | 311 | 20,508 | 19.7 | 159,335 |
| S30 | 384 | 32k | 200 | 299 | 21,374 | 19.3 | 0 |
| S30 | 384 | 8k | 200 | 58 | 26,794 | 92.9 | 0 |

### known-answer counters (cmp118p4.py)
```
ALL16_m128L8: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
ALL16_m160L16: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
ALL16_m256L16-32: rows 400 evicted tokens run-time 92383 vs ledger sim 92383 (OK), rows 121 vs 121; check_ok 968 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
ALL16_m384L8-32: rows 400 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
PK_m128L8: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
PK_m160L16: rows 200 evicted tokens run-time 323428 vs ledger sim 323428 (OK), rows 194 vs 194; check_ok 1552 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
PK_m256L16-32: rows 400 evicted tokens run-time 674502 vs ledger sim 674502 (OK), rows 199 vs 199; check_ok 1592 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
PK_m384L8-32: rows 400 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S-9_m128L8: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S-9_m160L16: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S-9_m256L16-32: rows 400 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S-9_m384L8-32: rows 400 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S20_m128L8: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S20_m160L16: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S20_m256L16: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S20_m256L32: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S20_m384L32: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S20_m384L8: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S30_m128L8: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S30_m160L16: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S30_m256L16: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S30_m256L32: rows 200 evicted tokens run-time 159335 vs ledger sim 159335 (OK), rows 137 vs 137; check_ok 1096 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S30_m384L32: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
S30_m384L8: rows 200 evicted tokens run-time 0 vs ledger sim 0 (OK), rows 0 vs 0; check_ok 0 fail 0 slot_mismatch 0 ring_zero 0 over_rows 0 preempted 0 over_M 0 s32 0 row0
```
