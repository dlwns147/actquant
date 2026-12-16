## rows: per plan (60 = 30 items x 2 seeds)
DG82: n 60, cap hit 12 (20.0 %), mean n_gen 8066, rows with a 64-gram repeat 8, of cap-hit rows with repeat 2/12; of non-cap rows with repeat 6/48
   cap-hit rows (teacher-scored, last 512 before cap): P_teacher(student token) 0.771, mean NLL of student token 0.477, P_teacher(EOS) mean 2.01e-08 max-in-window mean 4.11e-06, absent-from-top128 0.000; median first-repeat pos of cap rows 10048.5
DW82: n 60, cap hit 14 (23.3 %), mean n_gen 9329, rows with a 64-gram repeat 14, of cap-hit rows with repeat 6/14; of non-cap rows with repeat 8/46
   cap-hit rows (teacher-scored, last 512 before cap): P_teacher(student token) 0.785, mean NLL of student token 0.442, P_teacher(EOS) mean 5.74e-09 max-in-window mean 1.70e-06, absent-from-top128 0.000; median first-repeat pos of cap rows 4582.5

## paired DG82 - DW82 per (item, seed); SE over 60 pairs
cap hit (0/1): n 60, mean -0.03333 ± 0.053
n_gen: n 60, mean -1263 ± 541
first 64-gram repeat position (both repeat): n 5, mean +2418 ± 1.32e+03
has 64-gram repeat (0/1): n 60, mean -0.1 ± 0.0567
P_teacher(student next token), last 512 (all rows): n 60, mean +0.004497 ± 0.01
NLL_teacher(student next token), last 512: n 60, mean -0.009155 ± 0.0216
P_teacher(EOS), mean over last 512: n 60, mean +6.48e-05 ± 0.000103
P_teacher(EOS), max over last 512: n 60, mean +0.03318 ± 0.0528
P_teacher(EOS) mean, rows where either capped: n 18, mean +0.0002152 ± 0.000348
NLL_teacher, rows where either capped: n 18, mean -0.01513 ± 0.0697

## per-row table (cap, n_gen, first repeat, p_next, p_eos)
| item | k | DG82 cap/n/rep/p_next/p_eos | DW82 cap/n/rep/p_next/p_eos |
|---|---|---|---|
| mathtrain|algebra|1005 | 0 | 0/13257/4401/0.93/1.9e-03 | 1/16384/5653/0.73/2.1e-09 |
| mathtrain|algebra|1005 | 1 | 1/16384/None/0.83/1.5e-08 | 1/16384/None/0.74/8.3e-10 |
| mathtrain|algebra|192 | 0 | 1/16384/None/0.74/1.6e-07 | 1/16384/None/0.76/3.0e-10 |
| mathtrain|algebra|283 | 0 | 1/16384/None/0.81/2.0e-11 | 1/16384/None/0.75/5.8e-11 |
| mathtrain|algebra|283 | 1 | 1/16384/None/0.72/2.2e-10 | 1/16384/None/0.73/2.1e-09 |
| mathtrain|counting_and_probability|358 | 1 | 1/16384/None/0.72/1.6e-09 | 1/16384/9078/0.82/4.1e-08 |
| mathtrain|counting_and_probability|477 | 0 | 1/16384/None/0.75/7.4e-09 | 0/14501/None/0.91/2.0e-03 |
| mathtrain|counting_and_probability|477 | 1 | 1/16384/None/0.82/2.1e-12 | 1/16384/None/0.82/1.3e-14 |
| mathtrain|geometry|50 | 1 | 1/16384/None/0.76/3.3e-08 | 0/6754/None/0.95/2.0e-03 |
| mathtrain|intermediate_algebra|1032 | 0 | 0/5847/None/0.93/2.0e-03 | 1/16384/1992/0.86/6.2e-13 |
| mathtrain|intermediate_algebra|1103 | 1 | 0/11918/7827/0.94/1.9e-03 | 1/16384/4121/0.77/1.6e-11 |
| mathtrain|intermediate_algebra|195 | 0 | 0/10522/None/0.89/2.0e-03 | 1/16384/None/0.66/1.4e-08 |
| mathtrain|intermediate_algebra|842 | 0 | 1/16384/8635/0.75/1.7e-08 | 1/16384/4646/0.86/5.6e-11 |
| mathtrain|intermediate_algebra|842 | 1 | 1/16384/None/0.77/2.3e-10 | 0/8370/6729/0.96/1.9e-03 |
| mathtrain|number_theory|148 | 0 | 1/16384/None/0.81/3.5e-09 | 1/16384/None/0.88/1.6e-10 |
| mathtrain|number_theory|148 | 1 | 0/13833/None/0.95/1.9e-03 | 1/16384/4519/0.90/8.8e-12 |
| mathtrain|prealgebra|348 | 1 | 1/16384/11462/0.76/6.6e-09 | 0/9269/None/0.85/2.0e-03 |
| mathtrain|precalculus|465 | 0 | 0/9559/None/0.92/1.9e-03 | 1/16384/None/0.71/1.9e-08 |