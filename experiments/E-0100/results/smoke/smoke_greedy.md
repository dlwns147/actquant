# E-0100 exec_2 greedy smoke (job E-0100-gsanity 1754524; analysis check E-0100-anacheck2 1754568)
t = 2K, 4 traces x 8 slots, 256 greedy steps, Tmax 33,792, sdpa, RTXPro6000, wcheck 0 differences. Raw: gsanity.json.

| check | expected | actual | tolerance |
|---|---|---|---|
| R repeated: rows differing / margins equal | 0 / true | 0 / true | exact |
| same-format switch vs R: rows differing / margins equal | 0 / true | 0 / true | exact |
| one trace in 8 slots: rows differing across slots (R, R_again, same, K, S) | 0 | 0 | exact |
| S: GGA decode vs codec reference, mismatches | 0 | 0 of 17,179,869,184 | exact |
| K, S differ from R | > 0 rows | 32, 32 of 32 | - |

Known-answer contrast (analysis on stand-in files = sample 0 of the sampled pilot, t = 16K, 12 traces): K loses exactly one
trace R solves and gains none, S matches R on correctness -> K - R = -1/12 = -0.083, S - K = +0.083. analyze100 printed
-0.083 and +0.083. (Stand-in numbers are not results.)

Code hash at launch: bfa70783eb4e5813. score.py not run (pre-lock probe, no registered metric rows produced).
