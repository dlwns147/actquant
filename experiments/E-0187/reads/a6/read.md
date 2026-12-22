**Drop the churn/increment split and LAZY as built. Skip stage G.** The next target should be joint rounding and grid refitting, with a test that separates spacing growth from rounding noise.

### The split is valid but unusable

I recomputed all 24 histories × 768 heads × 257 writes at HX1017’s recorded widths. Maximum relative reconstruction residual was \(2.85\times10^{-15}\).

| Width | Heads | C/I, grids a/b | Cancellation a/b |
|---|---:|---:|---:|
| Total | 768 | 0.853 / 0.876 | 0.623 / 0.847 |
| 2 | 421 | 1.251 / 1.358 | 0.785 / 0.646 |
| 3 | 163 | 0.461 / 0.151 | 0.567 / 0.298 |
| 4 | 98 | 0.234 / 0.594 | 0.073 / 0.763 |
| 6+8 | 86 | 0.370 / 0.979 | −0.598 / 0.976 |

Every class fails the frozen 0.5 threshold on at least one grid. Excluding c000T leaves total cancellation 0.626/0.846 and 2-bit 0.784/0.643. Late writes agree.

C wins in all 24 two-bit histories on both grids, but on grid a its squared read contribution is 2.631× HX, I is 2.102×, and their cross term is −3.714×. Removing either destroys substantial cancellation. Wide-head clamping alone cannot explain this failure.

### Why held grids lose

| Layout | Post-write error/HX | Engine-read error/HX | Writes saturating | Squared spacing/HX |
|---|---:|---:|---:|---:|
| LAZY | 5,528 | 3,929 | 99.72% | 6,593 |
| LAZYN | 1.95 | 1.57 | 76.63% | 555 |
| HOLDQ | 21.95 | 18.81 | 99.56% | 30.25 |

LAZY loses every history. Its post-write 95% paired bootstrap interval is [1,726, 10,413]. Boundary-matched HXB barely changes the result.

**Exploratory head analysis.** Two-bit heads (18,4) and (18,5) account for 95.0% of LAZY’s excess engine-read error and 57.8% of HOLDQ’s. Both saturate every write without a decay reset. LAZY re-encodes 93.8% of their elements and squared spacing reaches 271,393× HX pooled. Removing both still leaves LAZY at 211× and HOLDQ at 9.05×.

The code expands saturated row factors without shrinking them between resets. HOLDQ retains HX’s two-bit rounding yet loses 43× there, implicating the grid. Stochastic rounding amplifies the damage. Saturation frequency alone is insufficient evidence. At eight bits those same heads still saturate 99.3% of LAZY writes but lose only 1.17×.

LAZYN’s two-bit engine ratio is 1.294, falling to 0.995 [0.889, 1.106] excluding (21,4). Its spacing outliers need not dominate reads. Head (7,8) contributes 58% of excess squared spacing but only 0.038% of excess read error.

```
answer: NOT_USABLE overall and every width. Drop LAZY as built, 5,528× HX post-write squared error.
from: out/replay_m0/*.npz, own-width paired sums, cancellation = 1 − ΣMM/Σ(CC+II), excess = Σ(layout−HX). Recomputed against score187d0.py.
rival: State-dependent rounding feedback may drive spacing growth as well as result from it. Saved aggregates cannot establish temporal direction or generation effects.
next: Replay the worst heads and matched controls with periodic full grid refits, unchanged rounding and explicit byte cost. If spacing and error recover together, pursue bounded refitting. If spacing recovers but error persists, target rounding feedback. Require full calibration before promotion.
```