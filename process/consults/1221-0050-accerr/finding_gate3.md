# E-0179 S4: Eq. 8-type and JSD costs re-measured on chat-template reasoning traces with the W4 model (12-20 23:xx)
Data: agg3/cost3.npz sha 4646d471... (agent, 4.1 GPU-h), same 12 split178 traces / 4016 reads / rep pipeline as S1; code/gate3_179.py. Truth as gate 1-2.
| cost (2-bit priced as nearest, matching the runs) | Spearman | resolved pairs | w/o G7 |
|---|---|---|---|
| C2 grad log p(</think>) (S2 V1) | 0.51 | 49/63 | 0.41, 36/50 |
| C5 grad log p(actual next token) = local part of Eq. 8, template + W4 | 0.50 | 46/63 | 0.39, 33/50 |
| CF Fisher (4 sampled tokens) = 8 x 2nd-order JSD, template + W4 | 0.26 | 39/63 | 0.10, 26/50 |
| flat readout error, no gradient (S2 V8) | 0.26 | 38/63 | 0.10, 25/50 |
| Eq. 8 as published (calib152: WikiText-2 plain text, FP16 model, future-token CE) | -0.22 | 25/63 | -0.45, 13/50 |
With 2-bit priced as quad (mismatched) every cost drops: C5 34/63, CF 32/63, C2 47/63.
Readings: (1) most of Eq. 8's failure is how/where it was measured, not the squared-gradient form: the label-gradient cost on template
reasoning traces with W4 nearly matches C2 (46 vs 49 of 63, not distinguishable). Bundled factors changed together vs calib152: data
(WikiText vs template reasoning), model (FP16 vs W4), horizon (future CE vs same token), codec pricing -- no single factor is credited.
(2) C2's </think> direction is not shown to be special: the actual-next-token direction does about as well. (3) JSD/Fisher (all directions
weighted by the output distribution) is no better than unweighted error: the useful signal is a specific direction (label / close), not
total distribution change. (4) Codec-matched pricing matters for every cost.
