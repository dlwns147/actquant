Short blind consult (max 400 words, no web, no code; the coordinator's written view is not shown). Read experiments/E-0190/plan.md "Stage 5" sections if you can (/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0190/plan.md).
Result of the CPU gate (24 calibration histories; no accuracy read): held-out within-layer equal-byte exchanges, O (projected output change after norm, gate, projection) is right on 91 % [86, 91] of the 2,312 exchanges where O and R (raw read error) disagree; cross-head terms flip 0.9 % of signs. The frozen rule says: generate the O plan.
But the DP also trades bits BETWEEN layers. O is the absolute squared change of the layer's contribution to the residual stream. Mean bits per layer 0..23:
DB7  4.7 3.3 3.2 3.2 3.6 3.2 3.5 3.5 3.4 3.2 2.7 3.0 3.0 2.6 2.6 2.8 2.4 2.1 2.3 2.2 2.2 2.5 2.3 2.5 (accuracy with RSR 82.0)
HX   4.8 3.4 3.3 3.4 3.6 3.6 3.3 3.2 3.3 2.7 2.8 3.2 3.4 3.1 3.0 2.8 2.2 2.3 2.3 2.2 2.2 2.4 2.2 2.3 (89.6; partly accuracy-chosen)
O    2.7 2.1 2.2 2.3 2.4 2.7 2.7 3.1 3.0 2.9 3.2 3.2 3.5 3.6 3.4 3.5 2.9 2.9 2.9 2.9 2.7 4.3 3.3 4.3
R    5.8 2.5 2.2 2.3 2.3 2.5 2.6 2.8 2.7 2.8 2.8 2.8 2.9 2.5 3.2 3.9 3.4 2.7 3.9 3.0 2.7 3.2 3.1 3.0
Layer share of the total 2-bit cost: R 92 % in layer 0; O 0.8 % in layer 0, 19 % / 17 % in layers 21 / 23. An outside paper (2611.38968) reports layer 0 as about 80 % of summed single-layer state sensitivity on this 4B model.
Total O cost: DB7 89.8k, HX 75.7k, O plan 19.1k.
Questions: 1. Should the O plan be generated as the frozen rule says? 2. If not, what is the principled between-layer unit, without any verdict data or fitted constant, and what minimal measurement does it need? 3. Is changing the cost now a legitimate correction or a second attempt, and how should it be recorded? 4. Cheapest check that would refute the corrected cost before the 634-item run?
