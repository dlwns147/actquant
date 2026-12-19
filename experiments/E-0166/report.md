# E-0166: own re-rounding error against bit width, common controls

status: p1 done (results/probes/p1.md)

## p1
- Answer: the head's own re-rounding error (full codec minus the queue-only chain) falls near the squared law, not the first power. Drop of ln per bit at token 4,096 (median over 96 heads, 95 % trace-bootstrap interval): 0.84 [0.77,0.86] (2→3), 1.21 [1.14,1.28] (3→4), 1.37 [1.31,1.40] (4→6), 1.39 [1.38,1.39] (6→8). The first power is 0.69 and the square is 1.39.
- The slow fall of the full local error (a) is 0.39, 0.44, 0.42, 0.17 per bit. It comes from a width-free fp8-queue floor (median tan² 1.9e-3, reached by own rounding at about 6 bits) and from a bimodal head mix. It does not come from re-rounding alone.
- At 2-4 bits one re-rounding is 0.24-0.68 of step²/12 and the per-token movement is a small fraction of the step. The "step²/12 whatever the crossing rate" statement of wlw1 does not describe the real codec at low width.
- Own-error energies add without net correlation at widths 3-8 (ratio true / decay-alone 0.95-1.00); width 2 adds about 20 %.
- Network (E-0157) tan² for the sampled heads is mostly local (local / network 0.83-0.97 median). Fed-in share is small for typical heads.
- Forecast from the 4-bit anchor: for the full error the first power and a common fitted slope are the least bad (RMSE of ln about 1.0). Squared and Eq. 8 per-head are worst (about 2.5). For the own part, the squared law and Eq. 8 beat first power.
- Verdict for the open item: the first-power price is not licensed as an allocation price by this probe. Eq. 8 stays the incumbent for the own-rounding part. No harm or accuracy was measured. The floor (queue) is width-free, which a width-aware price must treat separately.
- GPU-h about 0.6. Files: see p1.md.
