Continuations with all 3 arms: 96 (planned 576); incomplete: 96.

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

**Cost** (RTXPro6000, one 32-row slice at a time)
- K t=2048: 6.2 GPU-s per continuation (48 ms/step, mean steps 4096), held cache bytes per seq 115.8 MiB
- K t=16384: 6.2 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 220.7 MiB
- R t=2048: 6.1 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 122.6 MiB
- R t=16384: 6.3 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 261.6 MiB
- S t=2048: 8.2 GPU-s per continuation (64 ms/step, mean steps 4096), held cache bytes per seq 115.8 MiB
- full design at eligible n (101 trace x t units x 8 samples): R+K+S = 4.6 GPU-h; the 5 registered arms (+S6, Sb, costed at S's rate) = 8.3 GPU-h
