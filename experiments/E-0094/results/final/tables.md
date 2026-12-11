# E-0094 exec_11 tables (n = 300 common items; tiers T1, T24a, T24c; T24c arm 6 infeasible, exec_9)

Scorer: `mathscore.score_ids` (E-0074, as finalize85 / run94 / E-0089), applied by run94 when each row was written. finished = answer emitted before the 16,384-token cap (not hit_cap). Memory claims are about the modeled budget (hybrid formula, Q-038), not an end-to-end measured peak.

## Coverage (registered cells of branch (iii))

| cell | items | status |
|---|---|---|
| fp16 | 300 | ok |
| T1_uniform | 300 | ok |
| T1_knap | 300 | ok |
| T1_grid | 300 | ok |
| T1_knap_long | 300 | ok |
| T1_knap_short | 300 | ok |
| T24a_uniform | 300 | ok |
| T24a_knap | 300 | ok |
| T24a_grid | 300 | ok |
| T24a_knap_long | 300 | ok |
| T24a_knap_short | 300 | ok |
| T24a_prog | 300 | ok |
| T24c_uniform | 300 | ok |
| T24c_knap | 300 | ok |
| T24c_grid | 300 | ok |
| T24c_knap_long | 300 | ok |
| T24c_knap_short | 300 | ok |
| T24c arm 6 (prog) | - | infeasible at T24c (exec_9): not applicable, not missing |

## 1. Per tier and arm: accuracy, termination, tokens

| tier | arm | acc % | finished % | cap_open_think % | cap_after_think % | wrong_answer % | no_boxed / stop_open_think % | tokens mean/p50/p90 (finished) | tokens mean/p50/p90 (correct) |
|---|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | 90.3 | 96.0 | 3.0 | 1.0 | 5.7 | 0.0 | 4645 / 3429 / 9413 | 4439 / 3357 / 8971 |
| T1 | uniform | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | n/a | n/a |
| T1 | knap | 72.0 | 81.0 | 18.3 | 0.7 | 6.7 | 2.3 | 5280 / 4359 / 10165 | 5102 / 4238 / 9920 |
| T1 | grid | 70.0 | 79.7 | 19.3 | 1.0 | 7.0 | 2.7 | 5230 / 4276 / 9873 | 4950 / 4006 / 8836 |
| T1 | knap_long | 77.0 | 87.0 | 11.3 | 1.7 | 9.0 | 1.0 | 5400 / 4065 / 11330 | 4938 / 3912 / 9584 |
| T1 | knap_short | 72.0 | 79.0 | 19.7 | 1.3 | 6.0 | 1.0 | 4663 / 3727 / 8820 | 4572 / 3685 / 8474 |
| T24a | uniform | 89.7 | 95.0 | 4.7 | 0.3 | 5.3 | 0.0 | 4869 / 3643 / 10646 | 4686 / 3528 / 9874 |
| T24a | knap | 89.7 | 94.3 | 5.7 | 0.0 | 4.7 | 0.0 | 4912 / 3674 / 10189 | 4787 / 3588 / 9822 |
| T24a | grid | 88.3 | 93.3 | 5.0 | 1.7 | 5.0 | 0.0 | 4793 / 3636 / 10074 | 4645 / 3581 / 9652 |
| T24a | knap_long | 89.0 | 94.3 | 4.3 | 1.3 | 5.3 | 0.0 | 4840 / 3528 / 9884 | 4706 / 3396 / 9483 |
| T24a | knap_short | 89.7 | 94.7 | 4.7 | 0.7 | 5.0 | 0.0 | 4748 / 3586 / 10102 | 4623 / 3431 / 9693 |
| T24a | prog | 90.3 | 95.7 | 4.3 | 0.0 | 5.3 | 0.0 | 4715 / 3544 / 9401 | 4513 / 3450 / 9023 |
| T24c | uniform | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | n/a | n/a |
| T24c | knap | 84.0 | 89.3 | 9.3 | 1.3 | 4.7 | 0.7 | 5059 / 3682 / 10822 | 5045 / 3530 / 11625 |
| T24c | grid | 86.3 | 91.0 | 8.3 | 0.7 | 3.7 | 1.0 | 5180 / 3904 / 11370 | 5112 / 3896 / 11097 |
| T24c | knap_long | 88.0 | 95.7 | 4.3 | 0.0 | 7.0 | 0.7 | 4963 / 3543 / 10203 | 4682 / 3390 / 9588 |
| T24c | knap_short | 86.3 | 91.3 | 8.7 | 0.0 | 4.7 | 0.3 | 4781 / 3664 / 9906 | 4652 / 3646 / 9182 |

ftype levels seen: {'correct': 3788, 'wrong_answer': 255, 'cap_open_think': 993, 'cap_after_think': 35, 'no_boxed': 29}

Cells: accuracy % (cap-hit % of the same items).

## 2. Accuracy by MATH level

| tier | arm | level 1 (n=27) | level 2 (n=56) | level 3 (n=64) | level 4 (n=81) | level 5 (n=72) |
|---|---|---|---|---|---|---|
| fp16 | fp16 | 93 (cap 0) | 95 (cap 0) | 92 (cap 2) | 90 (cap 4) | 85 (cap 11) |
| T1 | uniform | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) |
| T1 | knap | 85 (cap 7) | 84 (cap 5) | 81 (cap 8) | 67 (cap 26) | 56 (cap 36) |
| T1 | grid | 89 (cap 7) | 82 (cap 5) | 81 (cap 8) | 65 (cap 25) | 49 (cap 43) |
| T1 | knap_long | 93 (cap 4) | 86 (cap 2) | 88 (cap 6) | 77 (cap 15) | 56 (cap 29) |
| T1 | knap_short | 85 (cap 4) | 88 (cap 4) | 77 (cap 14) | 68 (cap 28) | 56 (cap 39) |
| T24a | uniform | 96 (cap 0) | 95 (cap 0) | 94 (cap 0) | 90 (cap 6) | 79 (cap 14) |
| T24a | knap | 96 (cap 4) | 93 (cap 2) | 92 (cap 2) | 93 (cap 4) | 79 (cap 15) |
| T24a | grid | 96 (cap 0) | 95 (cap 0) | 92 (cap 2) | 90 (cap 5) | 75 (cap 21) |
| T24a | knap_long | 96 (cap 4) | 95 (cap 0) | 92 (cap 0) | 89 (cap 7) | 79 (cap 14) |
| T24a | knap_short | 96 (cap 0) | 95 (cap 0) | 92 (cap 2) | 91 (cap 4) | 79 (cap 17) |
| T24a | prog | 96 (cap 0) | 95 (cap 0) | 94 (cap 0) | 89 (cap 6) | 83 (cap 11) |
| T24c | uniform | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) |
| T24c | knap | 93 (cap 4) | 93 (cap 0) | 92 (cap 2) | 81 (cap 14) | 69 (cap 26) |
| T24c | grid | 93 (cap 4) | 95 (cap 0) | 92 (cap 2) | 89 (cap 9) | 69 (cap 25) |
| T24c | knap_long | 96 (cap 4) | 93 (cap 0) | 94 (cap 0) | 85 (cap 5) | 79 (cap 11) |
| T24c | knap_short | 100 (cap 0) | 95 (cap 2) | 89 (cap 5) | 88 (cap 5) | 71 (cap 25) |

## 3. Accuracy by subject

| tier | arm | subject Algebra (n=72) | subject Counting & Probability (n=23) | subject Geometry (n=26) | subject Intermediate Algebra (n=57) | subject Number Theory (n=37) | subject Prealgebra (n=50) | subject Precalculus (n=35) |
|---|---|---|---|---|---|---|---|---|
| fp16 | fp16 | 100 (cap 0) | 87 (cap 13) | 85 (cap 8) | 86 (cap 7) | 89 (cap 0) | 90 (cap 2) | 86 (cap 6) |
| T1 | uniform | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) |
| T1 | knap | 89 (cap 7) | 74 (cap 13) | 50 (cap 31) | 60 (cap 33) | 76 (cap 16) | 82 (cap 12) | 54 (cap 29) |
| T1 | grid | 92 (cap 6) | 70 (cap 26) | 46 (cap 38) | 58 (cap 37) | 70 (cap 14) | 82 (cap 10) | 46 (cap 29) |
| T1 | knap_long | 90 (cap 3) | 70 (cap 17) | 65 (cap 27) | 63 (cap 30) | 76 (cap 8) | 90 (cap 4) | 69 (cap 11) |
| T1 | knap_short | 89 (cap 8) | 74 (cap 26) | 69 (cap 19) | 56 (cap 35) | 73 (cap 19) | 80 (cap 14) | 51 (cap 34) |
| T24a | uniform | 100 (cap 0) | 91 (cap 9) | 81 (cap 12) | 81 (cap 12) | 86 (cap 5) | 92 (cap 2) | 89 (cap 0) |
| T24a | knap | 100 (cap 0) | 96 (cap 4) | 81 (cap 15) | 79 (cap 12) | 89 (cap 3) | 90 (cap 6) | 89 (cap 3) |
| T24a | grid | 99 (cap 1) | 91 (cap 9) | 73 (cap 19) | 79 (cap 14) | 89 (cap 0) | 92 (cap 6) | 86 (cap 3) |
| T24a | knap_long | 97 (cap 1) | 83 (cap 13) | 85 (cap 12) | 82 (cap 11) | 89 (cap 0) | 92 (cap 6) | 86 (cap 3) |
| T24a | knap_short | 100 (cap 0) | 91 (cap 9) | 77 (cap 15) | 82 (cap 11) | 89 (cap 0) | 94 (cap 4) | 83 (cap 6) |
| T24a | prog | 100 (cap 0) | 91 (cap 9) | 81 (cap 12) | 82 (cap 11) | 89 (cap 0) | 94 (cap 2) | 86 (cap 3) |
| T24c | uniform | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) | 0 (cap 100) |
| T24c | knap | 96 (cap 4) | 78 (cap 17) | 73 (cap 23) | 72 (cap 21) | 86 (cap 3) | 92 (cap 6) | 77 (cap 9) |
| T24c | grid | 93 (cap 7) | 83 (cap 13) | 77 (cap 15) | 77 (cap 18) | 89 (cap 3) | 96 (cap 4) | 80 (cap 6) |
| T24c | knap_long | 97 (cap 1) | 96 (cap 0) | 81 (cap 12) | 79 (cap 11) | 86 (cap 3) | 92 (cap 2) | 80 (cap 3) |
| T24c | knap_short | 97 (cap 3) | 87 (cap 9) | 81 (cap 15) | 72 (cap 23) | 86 (cap 3) | 92 (cap 4) | 83 (cap 6) |

## 4. Decision rules (paired bootstrap, 10000 resamples, seed 94094, differences in points)

### T1

Arm 4 = knap_long. Rule A: Bonferroni over m = 3 comparisons (['uniform', 'knap', 'grid']); A2: m = 4 (['uniform', 'knap', 'grid', 'knap_short']). Identical pick to arm 4 (checked in the pick files): {'uniform': False, 'knap': False, 'grid': False, 'knap_short': False}.

| rule | comparison | diff pts | lower | upper | note |
|---|---|---|---|---|---|
| A (m=3) | knap_long - uniform | +77.0 | +71.0 | +82.7 |  |
| A (m=3) | knap_long - knap | +5.0 | -0.7 | +11.0 |  |
| A (m=3) | knap_long - grid | +7.0 | +1.7 | +12.7 |  |
| A2 (m=4) | knap_long - uniform | +77.0 | +70.8 | +83.0 |  |
| A2 (m=4) | knap_long - knap | +5.0 | -1.0 | +11.0 |  |
| A2 (m=4) | knap_long - grid | +7.0 | +1.3 | +13.0 |  |
| A2 (m=4) | knap_long - knap_short | +5.0 | -1.0 | +10.7 |  |
| B (m=1, 95%) | knap_long - knap_short | +5.0 | +0.3 | +9.7 | full-trace recipe better |

**Rule A at T1: UNRESOLVED.  A2: does not beat family.  B: full-trace recipe better.**

(Reference, unadjusted 95% for knap_long - knap: +5.0 [+0.3, +9.7].)

Rule C / transitions vs knap at T1 (items; fin = finished before the cap):

| arm | net gain pts | cap->correct | correct->cap | wrong->correct (both fin) | correct->wrong (both fin) | cap->wrong(fin) | wrong(fin)->cap | both correct | both wrong/cap | termination share |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | -72.0 | 0 | 216 | 0 | 0 | 0 | 27 | 0 | 57 | - |
| grid | -2.0 | 16 | 21 | 6 | 7 | 4 | 3 | 188 | 55 | - |
| knap_long | +5.0 | 23 | 10 | 11 | 9 | 9 | 4 | 197 | 37 | 0.87 (termination) |
| knap_short | +0.0 | 18 | 22 | 9 | 5 | 4 | 6 | 189 | 47 | - |

### T24a

Arm 4 = knap_long. Rule A: Bonferroni over m = 4 comparisons (['uniform', 'knap', 'grid', 'prog']); A2: m = 5 (['uniform', 'knap', 'grid', 'knap_short', 'prog']). Identical pick to arm 4 (checked in the pick files): {'uniform': False, 'knap': False, 'grid': False, 'knap_short': False, 'prog': False}.

| rule | comparison | diff pts | lower | upper | note |
|---|---|---|---|---|---|
| A (m=4) | knap_long - uniform | -0.7 | -4.0 | +2.7 |  |
| A (m=4) | knap_long - knap | -0.7 | -4.0 | +2.7 |  |
| A (m=4) | knap_long - grid | +0.7 | -2.7 | +4.0 |  |
| A (m=4) | knap_long - prog | -1.3 | -4.7 | +2.0 |  |
| A2 (m=5) | knap_long - uniform | -0.7 | -4.0 | +2.7 |  |
| A2 (m=5) | knap_long - knap | -0.7 | -4.0 | +2.7 |  |
| A2 (m=5) | knap_long - grid | +0.7 | -2.7 | +4.3 |  |
| A2 (m=5) | knap_long - knap_short | -0.7 | -4.0 | +2.7 |  |
| A2 (m=5) | knap_long - prog | -1.3 | -4.7 | +2.0 |  |
| B (m=1, 95%) | knap_long - knap_short | -0.7 | -3.3 | +2.0 | unresolved |

**Rule A at T24a: UNRESOLVED.  A2: does not beat family.  B: unresolved.**

(Reference, unadjusted 95% for knap_long - knap: -0.7 [-3.3, +2.0].)

Rule C / transitions vs knap at T24a (items; fin = finished before the cap):

| arm | net gain pts | cap->correct | correct->cap | wrong->correct (both fin) | correct->wrong (both fin) | cap->wrong(fin) | wrong(fin)->cap | both correct | both wrong/cap | termination share |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | +0.0 | 5 | 4 | 0 | 1 | 3 | 2 | 264 | 21 | - |
| grid | -1.3 | 3 | 7 | 0 | 0 | 3 | 2 | 262 | 23 | - |
| knap_long | -0.7 | 6 | 7 | 1 | 2 | 3 | 2 | 260 | 19 | - |
| knap_short | +0.0 | 6 | 8 | 2 | 0 | 3 | 0 | 261 | 20 | - |
| prog | +0.7 | 7 | 5 | 1 | 1 | 3 | 1 | 263 | 19 | 1.00 (termination) |

### T24c

Arm 4 = knap_long. Rule A: Bonferroni over m = 3 comparisons (['uniform', 'knap', 'grid']); A2: m = 4 (['uniform', 'knap', 'grid', 'knap_short']). Identical pick to arm 4 (checked in the pick files): {'uniform': False, 'knap': False, 'grid': False, 'knap_short': False}.

| rule | comparison | diff pts | lower | upper | note |
|---|---|---|---|---|---|
| A (m=3) | knap_long - uniform | +88.0 | +83.3 | +92.0 |  |
| A (m=3) | knap_long - knap | +4.0 | +0.0 | +8.0 |  |
| A (m=3) | knap_long - grid | +1.7 | -2.0 | +5.7 |  |
| A2 (m=4) | knap_long - uniform | +88.0 | +83.0 | +92.3 |  |
| A2 (m=4) | knap_long - knap | +4.0 | +0.0 | +8.3 |  |
| A2 (m=4) | knap_long - grid | +1.7 | -2.3 | +5.7 |  |
| A2 (m=4) | knap_long - knap_short | +1.7 | -2.0 | +5.7 |  |
| B (m=1, 95%) | knap_long - knap_short | +1.7 | -1.3 | +4.7 | unresolved |

**Rule A at T24c: UNRESOLVED.  A2: does not beat family.  B: unresolved.**

(Reference, unadjusted 95% for knap_long - knap: +4.0 [+0.7, +7.3].)

Rule C / transitions vs knap at T24c (items; fin = finished before the cap):

| arm | net gain pts | cap->correct | correct->cap | wrong->correct (both fin) | correct->wrong (both fin) | cap->wrong(fin) | wrong(fin)->cap | both correct | both wrong/cap | termination share |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | -84.0 | 0 | 252 | 0 | 0 | 0 | 16 | 0 | 32 | - |
| grid | +2.3 | 10 | 6 | 5 | 2 | 1 | 0 | 244 | 32 | 0.57 (termination) |
| knap_long | +4.0 | 15 | 3 | 4 | 4 | 7 | 0 | 245 | 22 | 1.00 (termination) |
| knap_short | +2.3 | 9 | 5 | 5 | 2 | 3 | 1 | 245 | 30 | 0.57 (termination) |

## 5. C-0161 status (rule A)

Per tier: {'T1': 'UNRESOLVED', 'T24a': 'UNRESOLVED', 'T24c': 'UNRESOLVED'}. **C-0161 over the three decision tiers (T1, T24a, T24c): held.** Branch-(iii)-only (T1, T24a): held. (supported = REPLACE at >= 1 tier and LOSS at none; killed = LOSS at every decision tier; else held.)

## 6. Memory: modeled deployed bytes (Q-038 function `picks94.deployed`; arm 6 with the Q-039 extra) vs tier x 1.01, and measured peak

| tier | arm | modeled deployed GiB | tier GiB | cap (x1.01) GiB | over tier % | fits cap | measured peak GiB (max_memory_allocated, includes the engine's resident weights; not the registered hybrid number) | deployment peak alloc GiB (engine94dep, exec_10) | slack to cap | fits (alloc) |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | uniform | 6.234 | 6.173 | 6.235 | +0.98 | True | 48.95 | 5.609 | +0.626 | True |
| T1 | knap | 6.219 | 6.173 | 6.235 | +0.75 | True | 20.43 | 5.586 | +0.649 | True |
| T1 | grid | 6.219 | 6.173 | 6.235 | +0.75 | True | 21.2 | 5.587 | +0.648 | True |
| T1 | knap_long | 6.220 | 6.173 | 6.235 | +0.76 | True | 21.2 | 5.588 | +0.646 | True |
| T1 | knap_short | 6.219 | 6.173 | 6.235 | +0.75 | True | 20.28 | 5.586 | +0.648 | True |
| T24a | uniform | 18.622 | 18.456 | 18.641 | +0.90 | True | 32.94 | 18.954 | -0.314 | False |
| T24a | knap | 18.614 | 18.456 | 18.641 | +0.86 | True | 30.78 | 18.947 | -0.307 | False |
| T24a | grid | 18.271 | 18.456 | 18.641 | -1.00 | True | 30.32 | 18.600 | +0.040 | True |
| T24a | knap_long | 18.622 | 18.456 | 18.641 | +0.90 | True | 31.46 | 18.960 | -0.320 | False |
| T24a | knap_short | 18.622 | 18.456 | 18.641 | +0.90 | True | 31.57 | 18.959 | -0.319 | False |
| T24a | prog | 18.612 | 18.456 | 18.641 | +0.85 | True | 18.59 | 18.300 | +0.340 | True |
| T24c | uniform | 14.234 | 14.101 | 14.242 | +0.95 | True | 25.79 | 14.534 | -0.292 | False |
| T24c | knap | 14.226 | 14.101 | 14.242 | +0.89 | True | 22.84 | 14.506 | -0.264 | False |
| T24c | grid | 14.234 | 14.101 | 14.242 | +0.95 | True | 22.9 | 14.515 | -0.273 | False |
| T24c | knap_long | 14.226 | 14.101 | 14.242 | +0.89 | True | 22.85 | 14.511 | -0.270 | False |
| T24c | knap_short | 14.222 | 14.101 | 14.242 | +0.86 | True | 22.88 | 14.506 | -0.264 | False |

