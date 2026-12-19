# How fast does the realized state error fall with the bit width? (record analysis, CPU, 12-19 16:0x)

Data: stat_*.npz of 15 replayed plans (DB7, HX1017, HG7, a/b/c/d rounds 1-3), 24 non-benchmark traces, W4 + K3, PW-S8. Error of a head = tan^2 of the angle between its quantized-run state and its fp32-run state (direction error; trace median). Eq. 8 table: E-0128/results/p52/calib152.npz. C_w: results/data/cw_head.npz. Drop = fall of the log per added bit (4^-b law = 1.39, 2^-b law = 0.69).

| quantity | 2->3 | 3->4 | 4->6 | 6->8 |
|---|---|---|---|---|
| Eq. 8 price, median over 768 heads | 1.03 | 1.58 | 1.47 | 1.41 |
| realized error at token 4,096, same head in plans that give it different widths (n = 162 / 131 / 106 / 57) | 0.56 | 0.45 | 0.62 | 0.65 |
| live readout error C_w, median | 0.36 | 0.08 | 0.41 | 0.51 |

- Same at tokens 1,024, 2,048, 8,192 (0.45-0.77). One head at one width varies little between plans (median SD of the log 0.05).
- Prediction of the error at a width the head did not have in the plans used (DB7, a, b rounds -> HX1017, HG7, c, d rounds; 311 head-width cells, token 4,096), RMSE of the log: 2^-b law 0.73, width ignored 1.17, 4^-b law 1.77, Eq. 8's own per-head drop 1.78. The 2^-b exponent was fixed before the fit, from the argument that a slow head re-rounds small updates, so errors enter only at boundary crossings (rate ~ |update| / step, size ~ step^2, product ~ step).
- Correction (wlw1, 15:45): the argument of the line above does not hold as stated. Under a uniform phase the crossing term cancels against the old residual and one re-rounding keeps mean square step^2/12; the 2^-b fit is an empirical law whose cause is open (E-0166).
- Limits: the same 24 traces in both sets; the error also carries what other heads and the KV cache feed in, which can flatten the curve too (a constant floor would flatten more at high widths; that is not seen); direction error is not harm; 4 flagged drifting heads are not separated. C_w already falls slowly, so part of this law sits in an existing rival. No accuracy used.
