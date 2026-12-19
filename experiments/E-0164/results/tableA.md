### B1a. Resync from identical state (4 items, 24 layers, 51 checkpoints t = 0..11, 15-17, 24, 32, 40, 48, 56 and every 64 to 1,984; queue fill and rollover at t < 16 included)

Codes unequal against the frozen reference (E2: packed engine vs reference from identical O + queue), of which explained / unexplained; E1: the packed engine's own pre-encode tile through the reference fit.

| plan | width | heads | codes (4 items x ckpts x 16,384 x heads) | E2 codes unequal | E2 unexplained | E2 col factors unequal | E2 row units unequal | E1 codes unequal | E1 unexplained |
|---|---|---|---|---|---|---|---|---|---|
| STEP579 | 2 | 382 | 1,276,772,352 | 103 | 0 | 1,267 | 981 | 16 | 0 |
| STEP579 | 4 | 118 | 394,395,648 | 74 | 0 | 467 | 124 | 48 | 0 |
| STEP579 | 6 | 154 | 514,719,744 | 610 | 0 | 849 | 153 | 401 | 0 |
| STEP579 | 8 | 82 | 274,071,552 | 2,099 | 0 | 567 | 79 | 1,324 | 0 |
| GGA579 | 2 | 353 | 1,179,844,608 | 101 | 0 | 1,182 | 932 | 13 | 0 |
| GGA579 | 4 | 157 | 524,746,752 | 124 | 0 | 541 | 123 | 62 | 0 |
| GGA579 | 6 | 158 | 528,089,088 | 654 | 0 | 879 | 166 | 456 | 0 |
| GGA579 | 8 | 68 | 227,278,848 | 1,540 | 0 | 408 | 72 | 1,001 | 0 |
| DP579 | 2 | 242 | 808,845,312 | 97 | 0 | 825 | 667 | 10 | 0 |
| DP579 | 3 | 107 | 357,629,952 | 38 | 0 | 422 | 115 | 18 | 0 |
| DP579 | 4 | 134 | 447,873,024 | 105 | 0 | 466 | 100 | 58 | 0 |
| DP579 | 6 | 163 | 544,800,768 | 716 | 0 | 871 | 172 | 490 | 0 |
| DP579 | 8 | 112 | 374,341,632 | 2,370 | 0 | 642 | 101 | 1,598 | 0 |

### B1b. Queue after the step (bytes of all 8 slots of both factors; scales)

| plan | width | queue bytes unequal (P+V) | queue scales unequal | decoded O elements unequal after the step | layer output bf16 unequal | > 1 bf16 ulp |
|---|---|---|---|---|---|---|
| STEP579 | 2 | 5,959 | 184,922 | 193,552 | 2,306,376 | 7,223 |
| STEP579 | 4 | 1,736 | 44,923 | 61,600 | 697,301 | 1,456 |
| STEP579 | 6 | 2,335 | 56,717 | 122,402 | 760,996 | 816 |
| STEP579 | 8 | 1,237 | 30,761 | 81,982 | 434,291 | 405 |
| GGA579 | 2 | 5,501 | 175,588 | 181,120 | 2,116,439 | 6,188 |
| GGA579 | 4 | 2,343 | 61,460 | 70,219 | 955,759 | 2,487 |
| GGA579 | 6 | 2,403 | 57,358 | 127,893 | 835,581 | 1,066 |
| GGA579 | 8 | 1,075 | 23,745 | 60,879 | 325,165 | 314 |
| DP579 | 2 | 3,652 | 127,600 | 126,931 | 1,416,678 | 3,915 |
| DP579 | 3 | 1,808 | 45,687 | 44,222 | 675,602 | 2,282 |
| DP579 | 4 | 1,956 | 53,160 | 59,993 | 824,882 | 2,270 |
| DP579 | 6 | 2,532 | 60,089 | 127,677 | 891,445 | 1,275 |
| DP579 | 8 | 1,706 | 38,889 | 94,251 | 529,196 | 545 |

### B1c. Classification totals (all widths) and the fp8 queue classes

| plan | queue bytes unequal, slots 0-6 (explained / unexplained) | queue scales unequal, slots 0-6 (unexpl.) | slot 7 = fp8(beta k) bytes unequal (unexpl.) | slot 7 scales unequal (unexpl.) | prompt end: codes / row units / col factors unequal (unexpl.) | tile entries beyond bound, not in an R_0-byte row |
|---|---|---|---|---|---|---|
| STEP579 | 170 / 0 | 272,614 (0) | 11,097 (0) | 44,709 (0) | 36 / 22 / 48 (0) | 0 |
| GGA579 | 177 / 0 | 273,486 (0) | 11,145 (0) | 44,665 (0) | 33 / 22 / 47 (0) | 0 |
| DP579 | 165 / 0 | 279,330 (0) | 11,489 (0) | 46,095 (0) | 61 / 17 / 58 (0) | 128 |

### B1d. One chain per layer and item over 2,048 steps (free running: the reference keeps its own O and queue from the repository prompt-end encode)

Packed state and queue against the reference chain at t = 1 (first), t = 1,024 (mid) and t = 1,984 (last); sums over layers and 4 items. Counts of unequal values; queue fill counter unequal (all t): see last column.

| plan | width | codes first / mid / last | row units first / mid / last | col factors first / mid / last | queue bytes first / mid / last | queue scales first / mid / last | fill counter unequal (all ckpts) |
|---|---|---|---|---|---|---|---|
| STEP579 | 2 | 1 / 2,242,964 / 2,078,657 | 190 / 173,539 / 167,076 | 85 / 165,972 / 158,292 | 123 / 3,006 / 3,714 | 452 / 7,954 / 8,129 | 0 |
| STEP579 | 4 | 5 / 4,090,667 / 4,129,128 | 17 / 59,638 / 59,746 | 35 / 59,961 / 59,990 | 36 / 778 / 595 | 129 / 2,301 / 2,358 | 0 |
| STEP579 | 6 | 75 / 7,308,531 / 8,078,631 | 21 / 77,805 / 77,934 | 53 / 78,196 / 78,350 | 39 / 697 / 748 | 208 / 2,994 / 2,997 | 0 |
| STEP579 | 8 | 191 / 4,609,118 / 4,870,320 | 8 / 40,604 / 41,168 | 37 / 41,338 / 41,581 | 26 / 387 / 583 | 93 / 1,628 / 1,590 | 0 |
| GGA579 | 2 | 0 / 1,936,439 / 1,898,243 | 114 / 158,778 / 152,329 | 72 / 151,283 / 143,694 | 115 / 2,654 / 3,293 | 408 / 7,455 / 7,613 | 0 |
| GGA579 | 4 | 16 / 5,268,837 / 5,329,057 | 13 / 79,300 / 79,183 | 34 / 79,630 / 79,672 | 28 / 1,023 / 1,336 | 173 / 3,140 / 3,184 | 0 |
| GGA579 | 6 | 67 / 7,669,758 / 8,285,512 | 19 / 79,789 / 80,011 | 63 / 80,269 / 80,427 | 49 / 526 / 900 | 203 / 2,999 / 3,011 | 0 |
| GGA579 | 8 | 90 / 3,749,168 / 3,946,173 | 9 / 33,873 / 34,125 | 21 / 34,244 / 34,420 | 9 / 320 / 265 | 89 / 1,318 / 1,281 | 0 |
| DP579 | 2 | 0 / 1,073,298 / 1,007,196 | 92 / 102,573 / 96,477 | 56 / 95,854 / 89,210 | 87 / 1,829 / 2,522 | 280 / 5,173 / 5,312 | 0 |
| DP579 | 3 | 9 / 1,715,153 / 1,699,258 | 37 / 53,393 / 52,323 | 48 / 53,726 / 52,838 | 35 / 906 / 760 | 138 / 2,203 / 2,221 | 0 |
| DP579 | 4 | 15 / 4,401,623 / 4,354,635 | 12 / 67,611 / 67,360 | 28 / 67,876 / 67,881 | 31 / 977 / 1,307 | 155 / 2,696 / 2,713 | 0 |
| DP579 | 6 | 59 / 7,960,929 / 8,426,645 | 15 / 82,236 / 82,279 | 41 / 82,830 / 82,936 | 44 / 801 / 914 | 201 / 3,115 / 3,141 | 0 |
| DP579 | 8 | 239 / 6,137,758 / 6,496,697 | 18 / 55,694 / 56,191 | 56 / 56,336 / 56,676 | 18 / 423 / 509 | 136 / 2,132 / 2,103 | 0 |
