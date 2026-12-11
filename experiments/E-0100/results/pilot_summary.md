Continuations with all 3 arms: 32 (planned 576); incomplete: 0.

**t = 2048** (4 traces, 32 continuations per arm)
- disagreement with R: K 0.344, S 0.281; d = S - K mean -0.062, trace SD 0.072
- implied 95% half-width at eligible n = 45: 0.021 unadjusted, 0.026 at Holm's first step (alpha/3); SD x1.25 (80% upper bound at 12 traces): 0.032
- per trace (level, ref tokens left, K, S): 133 (L5, 2184, 0.38, 0.25); 2925 (L5, 3330, 0.75, 0.75); 4385 (L5, 7400, 0.00, 0.00); 6559 (L4, 1147, 0.25, 0.12)
- R: think closed within cap 0.469, correct 0.344, mean tokens 3435, types {'cap_open_think': 17, 'cap_after_think': 4, 'correct': 11}
- K: think closed within cap 0.406, correct 0.344, mean tokens 3354, types {'correct': 11, 'cap_open_think': 19, 'cap_after_think': 2}; diverged 32/32, first-divergence step median 44 (q25 24, q75 68), top-2 margin there median arm 0.81 / R 0.75, entropy 1.32
- S: think closed within cap 0.344, correct 0.312, mean tokens 3468, types {'cap_after_think': 1, 'cap_open_think': 21, 'correct': 10}; diverged 32/32, first-divergence step median 64 (q25 37, q75 141), top-2 margin there median arm 1.06 / R 1.00, entropy 1.52
- by level: Level 4: n 8, K 0.250, S 0.125; Level 5: n 24, K 0.375, S 0.333
- by ref tokens left: <=4096: n 24, K 0.458, S 0.375; >4096: n 8, K 0.000, S 0.000
- by R closed: False: n 17, K 0.176, S 0.118; True: n 15, K 0.533, S 0.467
- example K agrees: mathtrain|2925 sample 4: R answer `26` (correct, 2763 tok), K `26` (correct, 2395 tok), first divergence 36, margin 0.38
- example K disagrees: mathtrain|133 sample 5: R answer `None` (cap_after_think, 4096 tok), K `None` (cap_open_think, 4096 tok), first divergence 50, margin 1.50
- example S agrees: mathtrain|2925 sample 2: R answer `26` (correct, 2386 tok), S `26` (correct, 2508 tok), first divergence 63, margin 3.12
- example S disagrees: mathtrain|133 sample 5: R answer `None` (cap_after_think, 4096 tok), S `None` (cap_open_think, 4096 tok), first divergence 50, margin 2.00

**Cost** (RTXPro6000, one 32-row slice at a time)
- K t=2048: 7.8 GPU-s per continuation (61 ms/step, mean steps 4096), held cache bytes per seq 115.8 MiB
- R t=2048: 7.7 GPU-s per continuation (60 ms/step, mean steps 4096), held cache bytes per seq 122.6 MiB
- S t=2048: 9.8 GPU-s per continuation (76 ms/step, mean steps 4096), held cache bytes per seq 115.8 MiB
- full design at eligible n (101 trace x t units x 8 samples): R+K+S = 5.7 GPU-h; the 5 registered arms (+S6, Sb, costed at S's rate) = 10.1 GPU-h
