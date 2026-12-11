
## Greedy, run to completion (argmax; cap 32,768 total tokens; 1 continuation per trace; finished = <|im_end|> within the cap)
Rows per arm / t: K t2048: 45/45, K t8192: 32/33, K t16384: 23/23, R t2048: 45/45, R t8192: 32/33, R t16384: 23/23, S t2048: 45/45

**t = 2048** (45 of 45 eligible traces with R, K and S)
| arm | correct | finished | think closed | mean new tokens | agrees with R | failure types |
|---|---|---|---|---|---|---|
| R | 0.244 | 0.267 | 0.267 | 24708 | - | {'cap_open_think+loop': 27, 'correct': 11, 'cap_open_think': 6, 'wrong_answer': 1} |
| K | 0.178 | 0.178 | 0.178 | 26630 | 0.689 | {'correct': 8, 'cap_open_think+loop': 32, 'cap_open_think': 5} |
| S | 0.244 | 0.267 | 0.267 | 24356 | 0.778 | {'cap_open_think+loop': 28, 'correct': 11, 'cap_open_think': 5, 'wrong_answer': 1} |
- paired correct: K - R -0.067 [-0.222, +0.089], S - R +0.000 [-0.133, +0.133], S - K +0.067 [-0.067, +0.222]
- paired finished: K - R -0.089 [-0.244, +0.067], S - R +0.000 [-0.133, +0.133], S - K +0.089 [-0.067, +0.244]
- paired disagrees with R: S - K -0.089 [-0.244, +0.067]
- K first divergence from R: 45/45 diverge; step min 1, q25 9, median 43, q75 96, max 193; bins <32: 20, 32-255: 25, 256-1023: 0, >=1024: 0; at that step median top-2 margin R 0.125 / K 0.125, entropy R 1.41
- K correctness flips vs R: R right -> K wrong 8, R wrong -> K right 5, both right 3, both wrong 29
- S first divergence from R: 45/45 diverge; step min 3, q25 26, median 67, q75 104, max 400; bins <32: 16, 32-255: 26, 256-1023: 3, >=1024: 0; at that step median top-2 margin R 0.125 / S 0.125, entropy R 1.66
- S correctness flips vs R: R right -> S wrong 5, R wrong -> S right 5, both right 6, both wrong 29
- by level (correct R/K/S; agrees K/S; finished R/K/S): Level 3: n 8, 0.50/0.00/0.62; 0.50/0.62; 0.50/0.00/0.62; Level 4: n 10, 0.30/0.20/0.10; 0.90/0.80; 0.30/0.20/0.10; Level 5: n 27, 0.15/0.22/0.19; 0.67/0.81; 0.19/0.22/0.22
- by ref tokens left (correct R/K/S; agrees K/S; finished R/K/S): 4097-16384: n 18, 0.39/0.22/0.28; 0.44/0.67; 0.44/0.22/0.33; <=4096: n 8, 0.38/0.38/0.50; 0.75/0.88; 0.38/0.38/0.50; >16384: n 19, 0.05/0.05/0.11; 0.89/0.84; 0.05/0.05/0.11
- by R finished (correct R/K/S; agrees K/S; finished R/K/S): False: n 33, 0.00/0.15/0.15; 0.85/0.85; 0.00/0.15/0.15; True: n 12, 0.92/0.25/0.50; 0.25/0.58; 1.00/0.25/0.58
- by R correct (correct R/K/S; agrees K/S; finished R/K/S): False: n 34, 0.00/0.15/0.15; 0.82/0.85; 0.03/0.15/0.18; True: n 11, 1.00/0.27/0.55; 0.27/0.55; 1.00/0.27/0.55
- example K loss: mathtrain|1833: R `20` (correct, 12125 tok), K `None` (cap_open_think+loop, 30720 tok), first divergence 107, margin R 0.125 / K 0.375; K tail: "  The function is strictly monotonic.\n    So there are exactly two solutions.\n\n    So the sum is 20.\n\n    Wait, I should"
- example K win: mathtrain|1158: R `None` (cap_open_think+loop, 30720 tok), K `7 - 2\pi` (correct, 3381 tok), first divergence 100, margin R 0.125 / K 0.125; K tail: "2\\pi - 7) = -2\\pi + 7 = 7 - 2\\pi$.\n\n5.  **Final Result:**\n    The exact value is $7 - 2\\pi$.\n\n\\boxed{7 - 2\\pi}<|im_end|>"
- example K same outcome: mathtrain|133: R `15` (correct, 7092 tok), K `15` (correct, 3359 tok), first divergence 17, margin R 0.375 / K 0.000; K tail: "4(4) - 1 = 16 - 1 = 15$$\n$$x = 2(4) + 7 = 8 + 7 = 15$$\n\nThus, the value is 15.\n\n\\boxed{15}<|im_end|>"
- example S loss: mathtrain|1675: R `1` (correct, 2736 tok), S `None` (cap_open_think+loop, 30720 tok), first divergence 104, margin R 0.125 / S 0.000; S tail: "$?\n    Wait, what if the function was $g(x) = \\frac{2}{2+4x^2}$?\n    Wait, what if the function was $g(x) = \\frac{2}{2+4"
- example S win: mathtrain|1167: R `None` (cap_open_think+loop, 30720 tok), S `(-\infty, \infty)` (correct, 3507 tok), first divergence 92, margin R 0.125 / S 0.125; S tail: "The set of all real numbers is written in interval notation as $(-\\infty, \\infty)$.\n\n\\boxed{(-\\infty, \\infty)}<|im_end|>"
- example S same outcome: mathtrain|133: R `15` (correct, 7092 tok), S `15` (correct, 7747 tok), first divergence 35, margin R 0.000 / S 0.250; S tail: "_{old} = 4$$\n    Substituting back to find $x$:\n    $$x = 2(4) + 7 = 15$$\n\nThe value of $x$ is 15.\n\n\\boxed{15}<|im_end|>"

**t = 8192**: no trace has all of R / K / S yet.

**t = 16384**: no trace has all of R / K / S yet.

**Greedy cost** (decode + prefill of finished slices)
- K t=2048: 0.92 GPU-h, 2 slices, steps [30720, 30720], 54 ms per 32-row step
- K t=8192: 0.35 GPU-h, 1 slices, steps [24576], 51 ms per 32-row step
- K t=16384: 0.24 GPU-h, 1 slices, steps [16384], 51 ms per 32-row step
- R t=2048: 0.89 GPU-h, 2 slices, steps [30720, 30720], 52 ms per 32-row step
- R t=8192: 0.36 GPU-h, 1 slices, steps [24576], 51 ms per 32-row step
- R t=16384: 0.24 GPU-h, 1 slices, steps [16384], 51 ms per 32-row step
- S t=2048: 1.17 GPU-h, 2 slices, steps [30720, 30720], 69 ms per 32-row step
- total 4.18 GPU-h

## Sampled pilot (exec_1 + R2; 4,096 tokens)
Continuations with all 3 arms: 192 (planned 576); incomplete: 0.

**t = 2048** (12 traces, 96 continuations per arm)
- disagreement with R: K 0.115, S 0.094; d = S - K mean -0.021, trace SD 0.049
- implied 95% half-width at eligible n = 45: 0.014 unadjusted, 0.017 at Holm's first step (alpha/3); SD x1.25 (80% upper bound at 12 traces): 0.022
- per trace (level, ref tokens left, K, S): 133 (L5, 2184, 0.38, 0.25); 2925 (L5, 3330, 0.75, 0.75); 4385 (L5, 7400, 0.00, 0.00); 6559 (L4, 1147, 0.25, 0.12); 1833 (L3, 11654, 0.00, 0.00); 3447 (L5, 15035, 0.00, 0.00); 2558 (L5, 16512, 0.00, 0.00); 3871 (L3, 19005, 0.00, 0.00); 5345 (L5, 20411, 0.00, 0.00); 4075 (L4, 29353, 0.00, 0.00); 3070 (L5, 30974, 0.00, 0.00); 5568 (L4, 28002, 0.00, 0.00)
- seed-noise floor R2 (R at another seed) disagreement with R 0.146; paired K - R2 -0.031 [-0.083, +0.000], S - R2 -0.052 [-0.125, +0.000]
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
- seed-noise floor R2 (R at another seed) disagreement with R 0.177; paired K - R2 -0.042 [-0.094, +0.000], S - R2 -0.062 [-0.167, +0.021]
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
- full design at eligible n (101 trace x t units x 8 samples): R+K+S = 5.8 GPU-h; the 5 registered arms (+S6, Sb, costed at S's rate) = 12.0 GPU-h
