## J72 (gradient cost) vs JW72 (JSD cost)
width histogram J72: {2: 293, 4: 189, 6: 164, 8: 112, 16: 10, 32: 0}; JW72: {2: 256, 4: 216, 6: 176, 8: 120, 16: 0, 32: 0}
heads with different width: 230 / 768; JW72 wider: 138, narrower: 92
J72 groups (8 heads by rank) with mixed widths: 60 / 96 (JSD plans are group-uniform by construction: JW72 mixed 0)
per-layer mean bits (layer: a / b): 0:6.7/5.0 1:4.6/4.0 2:4.9/3.5 3:4.5/4.0 4:5.3/4.0 5:5.2/4.5 6:5.0/5.0 7:5.4/5.5 8:5.1/5.0 9:5.2/5.0 10:4.4/4.5 11:4.6/5.0 12:5.1/5.0 13:4.4/5.5 14:4.1/4.5 15:4.1/5.0 16:3.5/4.5 17:2.9/3.0 18:3.6/4.5 19:3.1/3.5 20:3.0/3.5 21:3.9/4.0 22:3.2/3.5 23:3.8/4.5
layers with largest summed bit difference (b-a): L0:-54, L2:-46, L4:-42, L13:+34, L15:+30, L16:+32
gradient cost (alpha x Eq.8) total: J72 5.128e-05, JW72 2.911e-04; over differing heads only: 1.753e-05 / 2.574e-04
JSD cost bin 0-2K: total J72 5.524e-04, JW72 5.119e-04; differing heads only 2.007e-04 / 1.602e-04
JSD cost bin 2-4K: total J72 1.695e-04, JW72 1.096e-04; differing heads only 1.005e-04 / 4.062e-05
JSD cost bin 4-8K: total J72 1.672e-04, JW72 9.042e-05; differing heads only 1.115e-04 / 3.467e-05
JSD cost bin 8-16K: total J72 2.078e-04, JW72 1.274e-04; differing heads only 1.241e-04 / 4.377e-05
narrowed by JSD plan: 92 heads, mean width 7.4->4.5; grad cost at J72 width 4.56e-06 -> at JW72 width 2.57e-04; JSD cost (all bins weighted equally) 2.81e-05 -> 4.49e-05
widened by JSD plan: 138 heads, mean width 3.7->5.7; grad cost at J72 width 1.30e-05 -> at JW72 width 7.99e-07; JSD cost (all bins weighted equally) 1.06e-04 -> 2.49e-05

## D82 (gradient cost) vs DW82 (JSD cost)
width histogram D82: {2: 298, 4: 189, 6: 165, 8: 107, 16: 9, 32: 0}; DW82: {2: 280, 4: 192, 6: 176, 8: 120, 16: 0, 32: 0}
heads with different width: 232 / 768; DW82 wider: 135, narrower: 97
D82 groups (8 heads by rank) with mixed widths: 57 / 96 (JSD plans are group-uniform by construction: DW82 mixed 0)
per-layer mean bits (layer: a / b): 0:6.7/5.0 1:4.6/4.0 2:4.7/3.5 3:4.5/4.0 4:5.3/4.0 5:5.2/4.5 6:4.9/4.5 7:5.4/5.0 8:5.0/5.0 9:5.1/5.0 10:4.4/4.5 11:4.6/5.0 12:4.8/5.0 13:4.4/5.5 14:3.9/4.5 15:4.1/5.0 16:3.4/4.5 17:2.9/3.0 18:3.6/4.0 19:2.9/3.5 20:3.0/3.5 21:3.9/4.0 22:3.2/3.5 23:3.8/4.5
layers with largest summed bit difference (b-a): L0:-54, L2:-38, L4:-42, L13:+34, L15:+30, L16:+34
gradient cost (alpha x Eq.8) total: D82 5.528e-05, DW82 2.975e-04; over differing heads only: 1.990e-05 / 2.622e-04
JSD cost bin 0-2K: total D82 5.593e-04, DW82 5.181e-04; differing heads only 2.065e-04 / 1.654e-04
JSD cost bin 2-4K: total D82 1.804e-04, DW82 1.153e-04; differing heads only 1.079e-04 / 4.291e-05
JSD cost bin 4-8K: total D82 1.822e-04, DW82 9.659e-05; differing heads only 1.225e-04 / 3.695e-05
JSD cost bin 8-16K: total D82 2.228e-04, DW82 1.333e-04; differing heads only 1.360e-04 / 4.646e-05
narrowed by JSD plan: 97 heads, mean width 7.0->4.2; grad cost at D82 width 5.74e-06 -> at DW82 width 2.61e-04; JSD cost (all bins weighted equally) 2.95e-05 -> 4.80e-05
widened by JSD plan: 135 heads, mean width 3.9->5.9; grad cost at D82 width 1.42e-05 -> at DW82 width 8.74e-07; JSD cost (all bins weighted equally) 1.14e-04 -> 2.49e-05

## group-level agreement of the two cost tables (96 groups, 8-head gradient sums vs JSD, per bin, per width)
bin 0-2K: Spearman by width (2,4,6,8,16): 0.94 0.87 0.55 0.36 0.37; sum over groups gradient/JSD at w2: 1.30e-01/5.16e-03, w8: 3.09e-05/4.45e-04
bin 2-4K: Spearman by width (2,4,6,8,16): 0.94 0.91 0.77 0.32 0.15; sum over groups gradient/JSD at w2: 1.30e-01/6.86e-03, w8: 3.09e-05/4.48e-05
bin 4-8K: Spearman by width (2,4,6,8,16): 0.94 0.91 0.75 0.35 0.21; sum over groups gradient/JSD at w2: 1.30e-01/7.87e-03, w8: 3.09e-05/3.00e-05
bin 8-16K: Spearman by width (2,4,6,8,16): 0.94 0.89 0.76 0.44 0.14; sum over groups gradient/JSD at w2: 1.30e-01/7.36e-03, w8: 3.09e-05/6.52e-05