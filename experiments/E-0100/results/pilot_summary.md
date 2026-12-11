Continuations with all 3 arms: 192 (planned 576); incomplete: 0.

**t = 2048** (12 traces, 96 continuations per arm)
- disagreement with R: K 0.115, S 0.094; d = S - K mean -0.021, trace SD 0.049
- implied 95% half-width at eligible n = 45: 0.014 unadjusted, 0.017 at Holm's first step (alpha/3); SD x1.25 (80% upper bound at 12 traces): 0.022
- per trace (level, ref tokens left, K, S): 133 (L5, 2184, 0.38, 0.25); 2925 (L5, 3330, 0.75, 0.75); 4385 (L5, 7400, 0.00, 0.00); 6559 (L4, 1147, 0.25, 0.12); 1833 (L3, 11654, 0.00, 0.00); 3447 (L5, 15035, 0.00, 0.00); 2558 (L5, 16512, 0.00, 0.00); 3871 (L3, 19005, 0.00, 0.00); 5345 (L5, 20411, 0.00, 0.00); 4075 (L4, 29353, 0.00, 0.00); 3070 (L5, 30974, 0.00, 0.00); 5568 (L4, 28002, 0.00, 0.00)
- R: think closed within cap 0.156, correct 0.115, mean tokens 3876, types {'cap_open_think': 81, 'cap_after_think': 4, 'correct': 11}
- K: think closed within cap 0.135, correct 0.115, mean tokens 3849, types {'correct': 11, 'cap_open_think': 83, 'cap_after_think': 2}; diverged 96/96, first-divergence step median 26 (q25 14, q75 50), top-2 margin there median arm 0.72 / R 0.75, entropy 1.51
- S: think closed within cap 0.115, correct 0.104, mean tokens 3887, types {'cap_after_think': 1, 'cap_open_think': 85, 'correct': 10}; diverged 96/96, first-divergence step median 42 (q25 24, q75 92), top-2 margin there median arm 0.81 / R 0.88, entropy 1.60
- by level: Level 3: n 16, K 0.000, S 0.000; Level 4: n 24, K 0.083, S 0.042; Level 5: n 56, K 0.161, S 0.143
- by ref tokens left: <=4096: n 24, K 0.458, S 0.375; >4096: n 72, K 0.000, S 0.000
- by R closed: False: n 81, K 0.037, S 0.025; True: n 15, K 0.533, S 0.467
- example K agrees: mathtrain|2925 sample 4: R answer `26` (correct, 2763 tok), K `26` (correct, 2395 tok), first divergence 36, margin 0.38
- example K disagrees: mathtrain|133 sample 5: R answer `None` (cap_after_think, 4096 tok), K `None` (cap_open_think, 4096 tok), first divergence 50, margin 1.50
- example S agrees: mathtrain|2925 sample 2: R answer `26` (correct, 2386 tok), S `26` (correct, 2508 tok), first divergence 63, margin 3.12
- example S disagrees: mathtrain|133 sample 5: R answer `None` (cap_after_think, 4096 tok), S `None` (cap_open_think, 4096 tok), first divergence 50, margin 2.00

**t = 16384** (12 traces, 96 continuations per arm)
- disagreement with R: K 0.135, S 0.115; d = S - K mean -0.021, trace SD 0.129
- implied 95% half-width at eligible n = 23: 0.053 unadjusted, 0.064 at Holm's first step (alpha/3); SD x1.25 (80% upper bound at 12 traces): 0.080
- per trace (level, ref tokens left, K, S): 3447 (L5, 699, 0.00, 0.00); 4002 (L4, 1403, 0.38, 0.38); 5075 (L5, 2219, 0.50, 0.12); 2631 (L5, 4363, 0.00, 0.12); 4738 (L4, 5692, 0.00, 0.00); 6791 (L5, 1870, 0.25, 0.38); 5277 (L5, 11646, 0.00, 0.00); 7068 (L3, 5538, 0.50, 0.38); 3016 (L5, 16586, 0.00, 0.00); 3370 (L3, 16551, 0.00, 0.00); 5508 (L5, 13620, 0.00, 0.00); 5902 (L5, 16594, 0.00, 0.00)
- R: think closed within cap 0.240, correct 0.115, mean tokens 3614, types {'wrong_answer': 8, 'correct': 11, 'cap_after_think': 4, 'cap_open_think': 73}
- K: think closed within cap 0.250, correct 0.115, mean tokens 3613, types {'wrong_answer': 8, 'cap_after_think': 5, 'correct': 11, 'cap_open_think': 72}; diverged 96/96, first-divergence step median 36 (q25 18, q75 67), top-2 margin there median arm 0.62 / R 0.62, entropy 1.42
- S: think closed within cap 0.198, correct 0.104, mean tokens 3681, types {'wrong_answer': 7, 'cap_after_think': 2, 'correct': 10, 'cap_open_think': 77}; diverged 96/96, first-divergence step median 26 (q25 16, q75 42), top-2 margin there median arm 0.88 / R 0.75, entropy 1.28
- by level: Level 3: n 16, K 0.250, S 0.188; Level 4: n 16, K 0.188, S 0.188; Level 5: n 64, K 0.094, S 0.078
- by ref tokens left: <=4096: n 32, K 0.281, S 0.219; >4096: n 64, K 0.062, S 0.062
- by R closed: False: n 73, K 0.082, S 0.041; True: n 23, K 0.304, S 0.348
- example K agrees: mathtrain|3447 sample 0: R answer `x \ge 8` (wrong_answer, 711 tok), K `x \ge 8` (wrong_answer, 675 tok), first divergence 30, margin 0.75
- example K disagrees: mathtrain|4002 sample 0: R answer `\frac{80}{9}` (correct, 1579 tok), K `None` (cap_after_think, 4096 tok), first divergence 41, margin 0.00
- example S agrees: mathtrain|3447 sample 0: R answer `x \ge 8` (wrong_answer, 711 tok), S `x \ge 8` (wrong_answer, 899 tok), first divergence 25, margin 1.25
- example S disagrees: mathtrain|4002 sample 2: R answer `\frac{80}{9}` (correct, 1667 tok), S `None` (cap_open_think, 4096 tok), first divergence 14, margin 0.25

**Cost** (RTXPro6000, one 32-row slice at a time)
- K t=2048: 6.2 GPU-s per continuation (48 ms/step, mean steps 4096), held cache bytes per seq 115.8 MiB
- K t=16384: 6.2 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 220.7 MiB
- R t=2048: 6.1 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 122.6 MiB
- R t=16384: 6.3 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 261.6 MiB
- R2 t=2048: 6.1 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 122.6 MiB
- R2 t=16384: 6.2 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 261.6 MiB
- S t=2048: 8.2 GPU-s per continuation (64 ms/step, mean steps 4096), held cache bytes per seq 115.8 MiB
- S t=16384: 19.0 GPU-s per continuation (147 ms/step, mean steps 4096), held cache bytes per seq 220.7 MiB
- full design at eligible n (101 trace x t units x 8 samples): R+K+S = 7.2 GPU-h; the 5 registered arms (+S6, Sb, costed at S's rate) = 13.3 GPU-h
