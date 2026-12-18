# Added numbers, computed from the same arrays (results/data/out/*/stat_*.npz, column 3 = residual after the best scalar multiple of the fp32 state, divided by the arm's OWN norm, i.e. the sine of the angle to the fp32 state; p1.md's "direction error" divides by the fp32 norm)
Medians over traces, switch at 2,048, plan P52DB7, at token 4,096 / 10,240 / 16,384. P = deployed scales, Y = scales from the fp32 shadow.
| head | P | Y |
|---|---|---|
| L19 H14 | 0.91 / 1.00 / 1.00 | 0.64 / 0.72 / 0.74 |
| L19 H15 | 0.86 / 1.00 / 1.00 | 0.66 / 0.75 / 0.73 |
| L22 H12 | 0.86 / 0.90 / 0.91 | 0.78 / 0.85 / 0.87 |
| L22 H16 | 0.99 / 0.98 / 0.98 | 0.56 / 0.64 / 0.67 |
| L22 H17 | 0.99 / 1.00 / 0.99 | 0.69 / 0.72 / 0.76 |
Late median over the other heads of the same layers: layer 19 P 0.49, Y 0.62; layer 22 P 0.37, Y 0.59. All heads: P 0.41, Y 0.58. Switch at 4,096 gives the same values within 0.03. P73HX1017 (55.8 % MATH development, against 46.7 % for P52DB7): the same five heads at 1.00 / 0.99 / 0.84-0.86 (L22 H12) / 0.98 / 0.99 under deployed scales.
