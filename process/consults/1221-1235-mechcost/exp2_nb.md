# E-0184 Exp 2 non-benchmark confirmation of J = {11, 12, 14} (DB7, p0, prereg_nb.md sha 8547a466...): CONFIRMED on both sides
Runs nb_00..04 (Slurm, br184b, MF 240): 200 E-0182 batch-a prompts (160 DeepScaleR math, 40 JSON struct), 6 arms, 1 free full-cap row each, common seed per prompt.
nostop %: R0 76.5, RJ 62.0, Rall 59.5 | H0 57.0, HJ 75.5, Hall 77.0 (math: R0 90.6 / H0 70.0 -- these fresh math prompts often exceed 16,384 tokens even with an exact state).
Paired, bootstrap over prompts (results/exp2/nb_effects.json):
 rescue RJ 14.5 [10.0, 19.5] = 85 % of Rall 17.0 [11.5, 23.0];  harm HJ 18.5 [13.5, 24.0] = 92 % of Hall 20.0 [14.5, 26.0].
 struct only (n = 40): rescue RJ 17.5 [7.5, 30.0] vs Rall 15.0; harm HJ 17.5 [7.5, 30.0] = Hall 17.5.
Validity (all-layer controls, CI excl 0) passes; rule (J >= 1/3 of all-layer, CI excl 0) passes on both sides -> CONFIRMED off-benchmark.
Note: the original prereg sentence 'decisions confirmed on non-benchmark prompts' is met for DB7 only; the coordinator's D1 (review 1221-0945) moves
the line to the deployed HX1017 + quad path, where this must be re-tested.
