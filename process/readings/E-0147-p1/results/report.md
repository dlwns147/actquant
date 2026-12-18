# E-0147 — tvs1 A5: K3-on |dL| 폭(2 vs 3) 평탄성

status: done (p1)

## Answer
**A5 fails on L12 h6 (both draws) and L1 h25 (s1); only L1 h25 s0 is flat → C-0176 stays PARK.** r = mean|dL|(w2)/mean|dL|(w3): s0 L1h25 1.025 [0.945,1.089]; s0 L12h6 1.285 [1.204,1.379]; s1 L1h25 1.185 [1.094,1.249]; s1 L12h6 1.223 [1.146,1.313]. The K3-off control could not be run from records (no K3-off rows saved).

## Table
See `results/probes/p1.md` (Korean; per head/draw means, r, CI, tails).

## Differs / same
- Prediction (flat on all K3-on heads): differs — 3 of 4 cells exclude 1, all with r > 1 (+18–29 %, not 2×).
- Same: heavy tails (max/median 16–87) as E-0145.
- Not done: K3-off control (rows absent); Stop-rule applied, no substitute measurement.
- Data: `/SSD/actquant_rloop/E-0145/out/*.pt` (read-only); code `code/flat147.py`.
