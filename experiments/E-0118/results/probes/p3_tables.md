items 120, seeds [0, 1, 2], rows 8640

| M (MB) | arm | all | 2-4K | 4-8K | 8-12K | 12-16K | mean n_gen | cap hit | rows evicted | ledger max (B) | over M | infeasible | preempted | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | PK | 70.0 | 93.3 | 84.4 | 51.1 | 51.1 | 9,026 | 105/360 | 140/360 | 127,552,608 | 0 | 0 | 0 | 0 |
| 128 | SPK (S-9) | 71.4 | 96.7 | 92.2 | 55.6 | 41.1 | 8,564 | 99/360 | 104/360 | 128,000,000 | 0 | 0 | 0 | 0 |
| 128 | SPK-S20 | 79.4 | 95.6 | 92.2 | 65.6 | 64.4 | 8,401 | 71/360 | 85/360 | 127,768,768 | 0 | 0 | 0 | 0 |
| 128 | SPK-S30 | 78.9 | 97.8 | 92.2 | 62.2 | 63.3 | 8,377 | 72/360 | 86/360 | 127,445,600 | 0 | 0 | 0 | 0 |
| 128 | SPK-ALL32 | 69.4 | 93.3 | 83.3 | 50.0 | 51.1 | 8,962 | 106/360 | 136/360 | 127,552,608 | 0 | 0 | 0 | 0 |
| 128 | SPK-ALL32 (row-0 fix) | 70.0 | 93.3 | 84.4 | 51.1 | 51.1 | 9,026 | 105/360 | 140/360 | 127,552,608 | 0 | 0 | 0 | 0 |
| 128 | SPK-ALL16 | 73.6 | 94.4 | 91.1 | 53.3 | 55.6 | 8,825 | 92/360 | 104/360 | 127,675,584 | 0 | 0 | 0 | 0 |
| 160 | PK | 75.8 | 95.6 | 88.9 | 63.3 | 55.6 | 8,910 | 86/360 | 94/360 | 160,000,000 | 0 | 0 | 0 | 0 |
| 160 | SPK (S-9) | 75.3 | 97.8 | 90.0 | 58.9 | 54.4 | 8,457 | 85/360 | 0/360 | 158,838,080 | 0 | 0 | 0 | 0 |
| 160 | SPK-S20 | 80.8 | 96.7 | 93.3 | 65.6 | 67.8 | 8,569 | 68/360 | 0/360 | 158,608,800 | 0 | 0 | 0 | 0 |
| 160 | SPK-S30 | 83.1 | 95.6 | 94.4 | 73.3 | 68.9 | 8,352 | 60/360 | 0/360 | 158,580,640 | 0 | 0 | 0 | 0 |
| 160 | SPK-ALL32 | 75.6 | 95.6 | 90.0 | 63.3 | 53.3 | 8,908 | 87/360 | 93/360 | 160,000,000 | 0 | 0 | 0 | 0 |
| 160 | SPK-ALL32 (row-0 fix) | 75.8 | 95.6 | 88.9 | 63.3 | 55.6 | 8,910 | 86/360 | 94/360 | 160,000,000 | 0 | 0 | 0 | 0 |
| 160 | SPK-ALL16 | 75.3 | 95.6 | 86.7 | 58.9 | 60.0 | 9,021 | 87/360 | 0/360 | 158,712,224 | 0 | 0 | 0 | 0 |

| M (MB) | contrast A - B | mean d (pt) | SD items | SE | 2-4K | 4-8K | 8-12K | 12-16K | A only | B only |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 | SPK (S-9) - PK | 1.4 | 28.1 | 2.6 | 3.3 (4.0) | 7.8 (4.1) | 4.4 (5.2) | -10.0 (6.4) | 42 | 37 |
| 128 | SPK-S20 - PK | 9.4 | 26.0 | 2.4 | 2.2 (4.2) | 7.8 (4.4) | 14.4 (5.5) | 13.3 (4.7) | 50 | 16 |
| 128 | SPK-S30 - PK | 8.9 | 23.6 | 2.2 | 4.4 (3.8) | 7.8 (3.8) | 11.1 (4.9) | 12.2 (4.7) | 51 | 19 |
| 128 | SPK-ALL32 - PK | -0.6 | 10.6 | 1.0 | 0.0 (0.0) | -1.1 (1.9) | -1.1 (2.5) | 0.0 (2.3) | 5 | 7 |
| 128 | SPK-ALL32 (row-0 fix) - PK | 0.0 | 0.0 | 0.0 | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 0 | 0 |
| 128 | SPK-ALL16 - PK | 3.6 | 24.7 | 2.3 | 1.1 (4.1) | 6.7 (3.7) | 2.2 (5.3) | 4.4 (5.0) | 42 | 29 |
| 128 | SPK-ALL16 - SPK-S30 | -5.3 | 22.9 | 2.1 | -3.3 (3.3) | -1.1 (2.5) | -8.9 (6.0) | -7.8 (4.1) | 20 | 39 |
| 128 | SPK-ALL16 - SPK-S20 | -5.8 | 22.7 | 2.1 | -1.1 (1.9) | -1.1 (4.1) | -12.2 (5.4) | -8.9 (4.2) | 16 | 37 |
| 128 | SPK-ALL32 - SPK-S30 | -9.4 | 23.7 | 2.2 | -4.4 (3.8) | -8.9 (3.9) | -12.2 (5.4) | -12.2 (4.1) | 18 | 52 |
| 128 | SPK-ALL32 - SPK-S20 | -10.0 | 27.2 | 2.5 | -2.2 (4.2) | -8.9 (4.5) | -15.6 (6.1) | -13.3 (4.7) | 16 | 52 |
| 160 | SPK (S-9) - PK | -0.6 | 29.0 | 2.6 | 2.2 (3.5) | 1.1 (4.7) | -4.4 (5.5) | -1.1 (7.1) | 32 | 34 |
| 160 | SPK-S20 - PK | 5.0 | 26.5 | 2.4 | 1.1 (3.4) | 4.4 (4.1) | 2.2 (6.0) | 12.2 (5.4) | 41 | 23 |
| 160 | SPK-S30 - PK | 7.2 | 24.5 | 2.2 | -0.0 (2.8) | 5.6 (3.6) | 10.0 (5.6) | 13.3 (5.2) | 42 | 16 |
| 160 | SPK-ALL32 - PK | -0.3 | 8.1 | 0.7 | 0.0 (0.0) | 1.1 (1.1) | 0.0 (2.3) | -2.2 (1.5) | 3 | 4 |
| 160 | SPK-ALL32 (row-0 fix) - PK | 0.0 | 0.0 | 0.0 | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 0 | 0 |
| 160 | SPK-ALL16 - PK | -0.6 | 26.6 | 2.4 | 0.0 (3.6) | -2.2 (3.9) | -4.4 (6.5) | 4.4 (5.0) | 31 | 33 |
| 160 | SPK-ALL16 - SPK-S30 | -7.8 | 22.8 | 2.1 | 0.0 (2.3) | -7.8 (3.5) | -14.4 (4.7) | -8.9 (5.3) | 17 | 45 |
| 160 | SPK-ALL16 - SPK-S20 | -5.6 | 24.6 | 2.2 | -1.1 (2.5) | -6.7 (4.3) | -6.7 (4.0) | -7.8 (6.3) | 22 | 42 |
| 160 | SPK-ALL32 - SPK-S30 | -7.5 | 25.0 | 2.3 | 0.0 (2.8) | -4.4 (3.5) | -10.0 (5.8) | -15.6 (5.2) | 17 | 44 |
| 160 | SPK-ALL32 - SPK-S20 | -5.3 | 27.7 | 2.5 | -1.1 (3.4) | -3.3 (4.3) | -2.2 (6.4) | -14.4 (5.5) | 24 | 43 |

| M (MB) | bin | best | acc | runner-up | margin (pt) | SE | all arms |
|---|---|---|---|---|---|---|---|
| 128 | 2-4K | SPK-S30 | 97.8 | SPK (S-9) | 1.1 | 2.5 | PK 93.3, SPK (S-9) 96.7, SPK-S20 95.6, SPK-S30 97.8, SPK-ALL32 93.3, SPK-ALL32 (row-0 fix) 93.3, SPK-ALL16 94.4 |
| 128 | 4-8K | SPK (S-9) | 92.2 | SPK-S20 | -0.0 | 4.5 | PK 84.4, SPK (S-9) 92.2, SPK-S20 92.2, SPK-S30 92.2, SPK-ALL32 83.3, SPK-ALL32 (row-0 fix) 84.4, SPK-ALL16 91.1 |
| 128 | 8-12K | SPK-S20 | 65.6 | SPK-S30 | 3.3 | 4.6 | PK 51.1, SPK (S-9) 55.6, SPK-S20 65.6, SPK-S30 62.2, SPK-ALL32 50.0, SPK-ALL32 (row-0 fix) 51.1, SPK-ALL16 53.3 |
| 128 | 12-16K | SPK-S20 | 64.4 | SPK-S30 | 1.1 | 4.1 | PK 51.1, SPK (S-9) 41.1, SPK-S20 64.4, SPK-S30 63.3, SPK-ALL32 51.1, SPK-ALL32 (row-0 fix) 51.1, SPK-ALL16 55.6 |
| 128 | all | SPK-S20 | 79.4 | SPK-S30 | 0.6 | 1.9 | PK 70.0, SPK (S-9) 71.4, SPK-S20 79.4, SPK-S30 78.9, SPK-ALL32 69.4, SPK-ALL32 (row-0 fix) 70.0, SPK-ALL16 73.6 |
| 160 | 2-4K | SPK (S-9) | 97.8 | SPK-S20 | 1.1 | 1.9 | PK 95.6, SPK (S-9) 97.8, SPK-S20 96.7, SPK-S30 95.6, SPK-ALL32 95.6, SPK-ALL32 (row-0 fix) 95.6, SPK-ALL16 95.6 |
| 160 | 4-8K | SPK-S30 | 94.4 | SPK-S20 | 1.1 | 2.5 | PK 88.9, SPK (S-9) 90.0, SPK-S20 93.3, SPK-S30 94.4, SPK-ALL32 90.0, SPK-ALL32 (row-0 fix) 88.9, SPK-ALL16 86.7 |
| 160 | 8-12K | SPK-S30 | 73.3 | SPK-S20 | 7.8 | 5.0 | PK 63.3, SPK (S-9) 58.9, SPK-S20 65.6, SPK-S30 73.3, SPK-ALL32 63.3, SPK-ALL32 (row-0 fix) 63.3, SPK-ALL16 58.9 |
| 160 | 12-16K | SPK-S30 | 68.9 | SPK-S20 | 1.1 | 5.2 | PK 55.6, SPK (S-9) 54.4, SPK-S20 67.8, SPK-S30 68.9, SPK-ALL32 53.3, SPK-ALL32 (row-0 fix) 55.6, SPK-ALL16 60.0 |
| 160 | all | SPK-S30 | 83.1 | SPK-S20 | 2.2 | 2.0 | PK 75.8, SPK (S-9) 75.3, SPK-S20 80.8, SPK-S30 83.1, SPK-ALL32 75.6, SPK-ALL32 (row-0 fix) 75.8, SPK-ALL16 75.3 |

| arm | tok/s min | max | mean | jobs |
|---|---|---|---|---|
| PK | 2,236 | 3,459 | 2,681 | 15 |
| SPK (S-9) | 1,313 | 1,419 | 1,375 | 15 |
| SPK-S20 | 1,098 | 1,170 | 1,137 | 12 |
| SPK-S30 | 965 | 1,124 | 1,038 | 12 |
| SPK-ALL16 | 1,339 | 1,502 | 1,431 | 6 |
| SPK-ALL32 (row-0 fix) | 886 | 940 | 921 | 6 |
| SPK-ALL32 | 886 | 1,005 | 930 | 6 |

| job | arm | sec | tok/s | preempt | over_rows |
|---|---|---|---|---|---|
| timing_PK_m160k0_all.jsonl | PK | 470 | 2,353 | 0 | 0 |
| timing_PK_m160k1_all.jsonl | PK | 422 | 2,393 | 0 | 0 |
| timing_PK_m160k2_all.jsonl | PK | 463 | 2,356 | 0 | 0 |
| timing_PK_m64k0_all.jsonl | PK | 495 | 3,459 | 0 | 0 |
| timing_PK_m64k1_all.jsonl | PK | 511 | 3,390 | 0 | 0 |
| timing_PK_m64k2_all.jsonl | PK | 506 | 3,359 | 0 | 0 |
| timing_SPK_m160k0_all.jsonl | SPK | 745 | 1,391 | 0 | 0 |
| timing_SPK_m160k1_all.jsonl | SPK | 699 | 1,413 | 0 | 0 |
| timing_SPK_m160k2_all.jsonl | SPK | 724 | 1,409 | 0 | 0 |
| timing_SPK_m64k0_all.jsonl | SPK | 823 | 1,419 | 0 | 0 |
| timing_SPK_m64k1_all.jsonl | SPK | 818 | 1,415 | 0 | 0 |
| timing_SPK_m64k2_all.jsonl | SPK | 831 | 1,406 | 0 | 0 |
| timing_PK_m128k0_all.jsonl | PK | 487 | 2,286 | 0 | 0 |
| timing_PK_m128k1_all.jsonl | PK | 473 | 2,236 | 0 | 0 |
| timing_PK_m128k2_all.jsonl | PK | 470 | 2,293 | 0 | 0 |
| timing_PK_m80k0_all.jsonl | PK | 494 | 2,904 | 0 | 0 |
| timing_PK_m80k1_all.jsonl | PK | 504 | 2,915 | 0 | 0 |
| timing_PK_m80k2_all.jsonl | PK | 520 | 2,890 | 0 | 0 |
| timing_PK_m96k0_all.jsonl | PK | 523 | 2,489 | 0 | 0 |
| timing_PK_m96k1_all.jsonl | PK | 474 | 2,392 | 0 | 0 |
| timing_PK_m96k2_all.jsonl | PK | 514 | 2,495 | 0 | 0 |
| timing_SPK_S20m128k0_all.jsonl | S20 | 917 | 1,106 | 0 | 0 |
| timing_SPK_S20m128k1_all.jsonl | S20 | 890 | 1,098 | 0 | 0 |
| timing_SPK_S20m128k2_all.jsonl | S20 | 897 | 1,151 | 0 | 0 |
| timing_SPK_S20m160k0_all.jsonl | S20 | 895 | 1,147 | 0 | 0 |
| timing_SPK_S20m160k1_all.jsonl | S20 | 865 | 1,156 | 0 | 0 |
| timing_SPK_S20m160k2_all.jsonl | S20 | 922 | 1,148 | 0 | 0 |
| timing_SPK_S20m80k0_all.jsonl | S20 | 1043 | 1,170 | 0 | 0 |
| timing_SPK_S20m80k1_all.jsonl | S20 | 1005 | 1,146 | 0 | 0 |
| timing_SPK_S20m80k2_all.jsonl | S20 | 1002 | 1,162 | 0 | 0 |
| timing_SPK_S20m96k0_all.jsonl | S20 | 1028 | 1,118 | 0 | 0 |
| timing_SPK_S20m96k1_all.jsonl | S20 | 942 | 1,141 | 0 | 0 |
| timing_SPK_S20m96k2_all.jsonl | S20 | 982 | 1,102 | 0 | 0 |
| timing_SPK_S30m128k0_all.jsonl | S30 | 1046 | 979 | 0 | 0 |
| timing_SPK_S30m128k1_all.jsonl | S30 | 904 | 1,077 | 0 | 0 |
| timing_SPK_S30m128k2_all.jsonl | S30 | 1054 | 965 | 0 | 0 |
| timing_SPK_S30m160k0_all.jsonl | S30 | 979 | 1,044 | 0 | 0 |
| timing_SPK_S30m160k1_all.jsonl | S30 | 878 | 1,124 | 0 | 0 |
| timing_SPK_S30m160k2_all.jsonl | S30 | 1019 | 979 | 0 | 0 |
| timing_SPK_S30m80k0_all.jsonl | S30 | 1165 | 1,092 | 0 | 0 |
| timing_SPK_S30m80k1_all.jsonl | S30 | 1168 | 1,086 | 0 | 0 |
| timing_SPK_S30m80k2_all.jsonl | S30 | 1170 | 1,082 | 0 | 0 |
| timing_SPK_S30m96k0_all.jsonl | S30 | 1151 | 1,048 | 0 | 0 |
| timing_SPK_S30m96k1_all.jsonl | S30 | 1126 | 983 | 0 | 0 |
| timing_SPK_S30m96k2_all.jsonl | S30 | 1094 | 1,000 | 0 | 0 |
| timing_SPK_m128k0_all.jsonl | SPK | 763 | 1,415 | 0 | 0 |
| timing_SPK_m128k1_all.jsonl | SPK | 722 | 1,350 | 0 | 0 |
| timing_SPK_m128k2_all.jsonl | SPK | 740 | 1,391 | 0 | 0 |
| timing_SPK_m80k0_all.jsonl | SPK | 843 | 1,347 | 0 | 0 |
| timing_SPK_m80k1_all.jsonl | SPK | 817 | 1,313 | 0 | 0 |
| timing_SPK_m80k2_all.jsonl | SPK | 814 | 1,350 | 0 | 0 |
| timing_SPK_m96k0_all.jsonl | SPK | 826 | 1,314 | 0 | 0 |
| timing_SPK_m96k1_all.jsonl | SPK | 791 | 1,355 | 0 | 0 |
| timing_SPK_m96k2_all.jsonl | SPK | 761 | 1,339 | 0 | 0 |
| timing_SPK_ALL16m128k0_all.jsonl | ALL16 | 768 | 1,404 | 0 | 0 |
| timing_SPK_ALL16m128k1_all.jsonl | ALL16 | 784 | 1,339 | 0 | 0 |
| timing_SPK_ALL16m128k2_all.jsonl | ALL16 | 731 | 1,435 | 0 | 0 |
| timing_SPK_ALL16m160k0_all.jsonl | ALL16 | 727 | 1,502 | 0 | 0 |
| timing_SPK_ALL16m160k1_all.jsonl | ALL16 | 744 | 1,419 | 0 | 0 |
| timing_SPK_ALL16m160k2_all.jsonl | ALL16 | 741 | 1,485 | 0 | 0 |
| timing_SPK_ALL32fm128k0_all.jsonl | ALL32f | 1194 | 933 | 0 | 0 |
| timing_SPK_ALL32fm128k1_all.jsonl | ALL32f | 1194 | 886 | 0 | 0 |
| timing_SPK_ALL32fm128k2_all.jsonl | ALL32f | 1147 | 940 | 0 | 0 |
| timing_SPK_ALL32fm160k0_all.jsonl | ALL32f | 1199 | 923 | 0 | 0 |
| timing_SPK_ALL32fm160k1_all.jsonl | ALL32f | 1098 | 920 | 0 | 0 |
| timing_SPK_ALL32fm160k2_all.jsonl | ALL32f | 1180 | 924 | 0 | 0 |
| timing_SPK_ALL32m128k0_all.jsonl | ALL32 | 1215 | 916 | 0 | 0 |
| timing_SPK_ALL32m128k1_all.jsonl | ALL32 | 1167 | 886 | 0 | 0 |
| timing_SPK_ALL32m128k2_all.jsonl | ALL32 | 1146 | 941 | 0 | 0 |
| timing_SPK_ALL32m160k0_all.jsonl | ALL32 | 1219 | 908 | 0 | 0 |
| timing_SPK_ALL32m160k1_all.jsonl | ALL32 | 1005 | 1,005 | 0 | 0 |
| timing_SPK_ALL32m160k2_all.jsonl | ALL32 | 1178 | 926 | 0 | 0 |
