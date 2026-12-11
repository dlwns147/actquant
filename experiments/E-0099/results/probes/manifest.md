# E-0099 manifest (seed 99099; MATH exclusions from 102 item files: 861 rows, 1417 texts)

| model | task | total | used_before | over_context | eligible | docs | screen | judge | in_min | in_med | in_max | ge32k | cap | think | limit | eligible_from_used_docs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | math | 3669 | 1228 | 0 | 2441 | 2441 | 200 | 2241 | 33 | 75 | 1078 | 0 | [32768] | [True] | 40960 | 0 |
| dense | lcb | 175 | 0 | 0 | 175 | 40 | 58 | 117 | 260 | 555 | 1732 | 0 | [32768] | [True] | 40960 | 0 |
| dense | zebra | 160 | 0 | 0 | 160 | 160 | 53 | 107 | 981 | 1196 | 1457 | 0 | [32768] | [True] | 40960 | 0 |
| dense | countdown_8k | 200 | 80 | 0 | 120 | 120 | 40 | 80 | 6548 | 6550 | 6551 | 0 | [9216] | [False] | 40960 | 0 |
| dense | travel_8k | 239 | 0 | 0 | 239 | 239 | 79 | 160 | 6001 | 6203 | 6343 | 0 | [9216] | [False] | 40960 | 0 |
| dense | path_2k | 200 | 0 | 0 | 200 | 200 | 66 | 134 | 4548 | 4655 | 4749 | 0 | [3072] | [False] | 40960 | 0 |
| dense | html_2k | 189 | 88 | 24 | 9 | 9 | 3 | 6 | 20772 | 26561 | 31071 | 0 | [3072] | [False] | 40960 | 9 |
| dense | lbv2 | 503 | 0 | 176 | 104 | 103 | 34 | 70 | 16461 | 24941 | 39927 | 15 | [1024] | [False] | 40960 | 0 |
| dense | ru_mk3 | 300 | 0 | 0 | 300 | 300 | 100 | 200 | 32311 | 32476 | 32645 | 0 | [128] | [False] | 40960 | 0 |
| dense | ru_vt | 300 | 0 | 0 | 300 | 300 | 100 | 200 | 32657 | 32667 | 32673 | 0 | [30] | [False] | 40960 | 0 |
| dense | ru_cwe | 300 | 0 | 0 | 300 | 300 | 100 | 200 | 32178 | 32444 | 32697 | 0 | [120] | [False] | 40960 | 0 |
| dense | ru_qa2 | 300 | 0 | 0 | 300 | 300 | 100 | 200 | 28527 | 31775 | 32748 | 0 | [32] | [False] | 40960 | 0 |
| hybrid | math | 3669 | 1228 | 0 | 2441 | 2441 | 200 | 2241 | 36 | 78 | 1119 | 0 | [32768] | [True] | 262144 | 0 |
| hybrid | lcb | 175 | 0 | 0 | 175 | 40 | 58 | 117 | 273 | 579 | 1766 | 0 | [32768] | [True] | 262144 | 0 |
| hybrid | zebra | 160 | 0 | 0 | 160 | 160 | 53 | 107 | 1068 | 1295 | 1568 | 0 | [32768] | [True] | 262144 | 0 |
| hybrid | countdown_8k | 200 | 80 | 0 | 120 | 120 | 40 | 80 | 6751 | 6753 | 6754 | 0 | [9216] | [False] | 262144 | 0 |
| hybrid | travel_8k | 239 | 0 | 0 | 239 | 239 | 79 | 160 | 6286 | 6487 | 6622 | 0 | [9216] | [False] | 262144 | 0 |
| hybrid | path_2k | 200 | 0 | 0 | 200 | 200 | 66 | 134 | 4720 | 4816 | 4895 | 0 | [3072] | [False] | 262144 | 0 |
| hybrid | html_2k | 189 | 88 | 14 | 20 | 13 | 6 | 14 | 16732 | 35932 | 59353 | 10 | [3072] | [False] | 65536 | 14 |
| hybrid | lbv2 | 503 | 0 | 126 | 159 | 158 | 53 | 106 | 16462 | 30177 | 64506 | 70 | [1024] | [False] | 65536 | 0 |
| hybrid | ru_mk3 | 300 | 0 | 0 | 300 | 300 | 100 | 200 | 30816 | 30967 | 31107 | 0 | [128] | [False] | 65536 | 0 |
| hybrid | ru_vt | 300 | 0 | 0 | 300 | 300 | 100 | 200 | 32507 | 32517 | 32528 | 0 | [30] | [False] | 65536 | 0 |
| hybrid | ru_cwe | 300 | 0 | 0 | 300 | 300 | 100 | 200 | 32072 | 32377 | 32624 | 0 | [120] | [False] | 65536 | 0 |
| hybrid | ru_qa2 | 300 | 0 | 0 | 300 | 300 | 100 | 200 | 28626 | 31667 | 32731 | 0 | [32] | [False] | 65536 | 0 |

`screen` / `judge` are item counts; the split is by source document (html: website_id; LongBench v2: context hash; LiveCodeBench: contest_id; others: one item = one document). The throughput-probe items (results/probes/probe_items.json: the last items of each judge split) have been generated on and must be dropped from judging (counts above still include them).
