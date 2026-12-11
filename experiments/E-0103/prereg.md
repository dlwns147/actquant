# E-0103 — PoC (PI-21): does a termination-hazard calibration score rank KV allocations by their cap rate better than dNLL?
kind: PoC, no new decoding of evaluation items (D-074 / D-075; gate in parallel).
- Arms already decoded on the same 400 MATH items at Tc: E-0097 T/fp, uniform KV2, knap, grid, knap_long, progressive
  (+ E-0096 KV4 / KV3 fp32 rows on the E-0090 200; + E-0098 rows as they land). Each has measured accuracy and cap rate.
- Scores on the 48 calibration traces (disjoint from the 400), teacher-forced, per allocation: (i) mean dNLL (existing,
  E-0097 / E-0098); (ii) closing hazard: change in log-prob of the fp trace's own end-of-thinking token and the answer
  tokens over the closing region; (iii) loop-entry hazard: probability mass on repeating the last n-gram at every position.
- Outcome: Spearman correlation across arms between each score and the measured cap rate (and accuracy).
- Predictions: WIN: Spearman(hazard, cap) >= .8 while Spearman(dNLL, cap) <= .4; KILL: the two within .2.
- Budget <= 3 GPU-h (teacher-forced passes), gs15 or Slurm RTXPro6000.
