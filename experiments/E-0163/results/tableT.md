### B1a. Resync from identical state (4 items, 24 layers, 21 checkpoints t = 0..11, 15-17, 24, 32, 40, 48, 56 and every 64 to 1,984; queue fill and rollover at t < 16 included)

Codes unequal against the frozen reference (E2: packed engine vs reference from identical O + queue), of which explained / unexplained; E1: the packed engine's own pre-encode tile through the reference fit.

| plan | width | heads | codes (4 items x ckpts x 16,384 x heads) | E2 codes unequal | E2 unexplained | E2 col factors unequal | E2 row units unequal | E1 codes unequal | E1 unexplained |
|---|---|---|---|---|---|---|---|---|---|
| DB7 | 2 | 491 | 675,741,696 | 30 | 1 | 677 | 561 | 6 | 0 |
| DB7 | 3 | 69 | 94,961,664 | 1 | 0 | 85 | 21 | 0 | 0 |
| DB7 | 4 | 113 | 155,516,928 | 10 | 0 | 144 | 31 | 4 | 0 |
| DB7 | 6 | 76 | 104,595,456 | 101 | 0 | 134 | 27 | 58 | 0 |
| DB7 | 8 | 19 | 26,148,864 | 160 | 0 | 48 | 7 | 96 | 0 |
| d | 2 | 427 | 587,661,312 | 27 | 1 | 597 | 483 | 5 | 0 |
| d | 3 | 163 | 224,329,728 | 5 | 0 | 202 | 49 | 3 | 0 |
| d | 4 | 89 | 122,486,784 | 12 | 0 | 96 | 31 | 5 | 0 |
| d | 6 | 69 | 94,961,664 | 133 | 0 | 115 | 16 | 73 | 0 |
| d | 8 | 20 | 27,525,120 | 236 | 0 | 63 | 13 | 115 | 0 |
| G7 | 2 | 659 | 906,952,704 | 31 | 1 | 861 | 712 | 6 | 0 |
| G7 | 4 | 49 | 67,436,544 | 4 | 0 | 54 | 17 | 3 | 0 |
| G7 | 6 | 28 | 38,535,168 | 37 | 0 | 58 | 10 | 32 | 0 |

### B1b. Queue after the step (bytes of all 8 slots of both factors; scales)

| plan | width | queue bytes unequal (P+V) | queue scales unequal | decoded O elements unequal after the step | layer output bf16 unequal | > 1 bf16 ulp |
|---|---|---|---|---|---|---|
| DB7 | 2 | 3,019 | 87,598 | 104,491 | 1,175,128 | 3,284 |
| DB7 | 3 | 394 | 9,615 | 8,218 | 165,783 | 342 |
| DB7 | 4 | 693 | 15,179 | 18,185 | 257,147 | 366 |
| DB7 | 6 | 415 | 9,901 | 19,574 | 162,853 | 138 |
| DB7 | 8 | 100 | 2,374 | 6,931 | 39,955 | 39 |
| d | 2 | 2,598 | 77,192 | 91,772 | 1,017,333 | 2,750 |
| d | 3 | 1,093 | 23,410 | 19,860 | 386,958 | 785 |
| d | 4 | 549 | 11,493 | 13,283 | 201,988 | 301 |
| d | 6 | 344 | 9,844 | 16,121 | 155,466 | 240 |
| d | 8 | 107 | 2,567 | 9,572 | 40,720 | 53 |
| G7 | 2 | 4,031 | 110,530 | 132,848 | 1,556,968 | 3,849 |
| G7 | 4 | 269 | 6,321 | 7,261 | 103,433 | 113 |
| G7 | 6 | 162 | 3,639 | 8,227 | 60,385 | 64 |

### B1c. Classification totals (all widths) and the fp8 queue classes

| plan | queue bytes unequal, slots 0-6 (explained / unexplained) | queue scales unequal, slots 0-6 (unexpl.) | slot 7 = fp8(beta k) bytes unequal (unexpl.) | slot 7 scales unequal (unexpl.) | prompt end: codes / row units / col factors unequal (unexpl.) | tile entries beyond bound, not in an R_0-byte row |
|---|---|---|---|---|---|---|
| DB7 | 61 / 0 | 105,643 (0) | 4,560 (0) | 19,024 (0) | 1 / 28 / 61 (0) | 0 |
| d | 64 / 0 | 105,496 (0) | 4,627 (0) | 19,010 (0) | 0 / 26 / 51 (0) | 0 |
| G7 | 60 / 0 | 102,233 (0) | 4,402 (0) | 18,257 (0) | 0 / 33 / 55 (0) | 0 |

### B1d. One chain per layer and item over 2,048 steps (free running: the reference keeps its own O and queue from the repository prompt-end encode)

Packed state and queue against the reference chain at t = 1 (first), t = 1,024 (mid) and t = 1,984 (last); sums over layers and 4 items. Counts of unequal values; queue fill counter unequal (all t): see last column.

| plan | width | codes first / mid / last | row units first / mid / last | col factors first / mid / last | queue bytes first / mid / last | queue scales first / mid / last | fill counter unequal (all ckpts) |
|---|---|---|---|---|---|---|---|
| DB7 | 2 | 1 / 12,331 / 956,512 | 131 / 18,074 / 191,664 | 85 / 15,211 / 165,294 | 157 / 3,746 / 4,132 | 567 / 10,328 / 10,429 | 0 |
| DB7 | 3 | 1 / 1,346 / 185,531 | 2 / 995 / 21,283 | 11 / 1,627 / 25,487 | 21 / 363 / 470 | 74 / 1,351 / 1,324 | 0 |
| DB7 | 4 | 6 / 2,765 / 517,122 | 11 / 1,657 / 37,260 | 44 / 2,627 / 42,522 | 11 / 529 / 456 | 101 / 2,145 / 2,106 | 0 |
| DB7 | 6 | 17 / 21,945 / 1,574,395 | 7 / 3,007 / 34,327 | 22 / 4,473 / 35,456 | 16 / 364 / 468 | 79 / 1,410 / 1,468 | 0 |
| DB7 | 8 | 6 / 16,440 / 613,585 | 0 / 747 / 8,325 | 3 / 1,399 / 8,800 | 0 / 39 / 41 | 24 / 336 / 354 | 0 |
| d | 2 | 1 / 11,855 / 832,018 | 116 / 16,109 / 163,301 | 73 / 13,779 / 141,093 | 130 / 3,189 / 3,728 | 474 / 9,027 / 9,166 | 0 |
| d | 3 | 1 / 3,415 / 520,659 | 13 / 2,777 / 52,003 | 53 / 4,350 / 61,412 | 49 / 1,108 / 877 | 190 / 3,164 / 3,128 | 0 |
| d | 4 | 0 / 3,303 / 669,277 | 4 / 1,378 / 31,774 | 14 / 1,863 / 35,633 | 6 / 684 / 440 | 88 / 1,666 / 1,693 | 0 |
| d | 6 | 17 / 16,509 / 1,489,136 | 5 / 2,329 / 29,903 | 19 / 3,612 / 30,906 | 12 / 301 / 564 | 71 / 1,314 / 1,335 | 0 |
| d | 8 | 5 / 20,570 / 626,001 | 0 / 917 / 8,894 | 2 / 1,484 / 9,383 | 2 / 51 / 127 | 21 / 360 / 372 | 0 |
| G7 | 2 | 1 / 12,998 / 1,018,248 | 197 / 21,116 / 241,689 | 114 / 18,110 / 210,461 | 189 / 4,623 / 4,987 | 722 / 13,577 / 13,553 | 0 |
| G7 | 4 | 0 / 4,067 / 287,994 | 3 / 1,317 / 15,225 | 9 / 1,813 / 17,948 | 17 / 216 / 194 | 58 / 914 / 954 | 0 |
| G7 | 6 | 10 / 6,083 / 531,415 | 4 / 839 / 12,212 | 10 / 1,269 / 12,692 | 1 / 224 / 134 | 33 / 499 / 514 | 0 |
