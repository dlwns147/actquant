# Round 9 — Claude (written before reading R9_codex.md)
Question: so what? Should we keep finding metrics? How should we find?

## Data first (tests/analysis/panel_power.py -> out/actquant/cpu/ppower_1686696.out; panel J concordance from ptrust_1686457.out)
I predicted the yardstick could not tell a better metric from J. WRONG.
- Eligible pairs vs s0le (19): a PERFECT metric would get 18.4 / 19 (SD 0.7, plug-in, so slightly optimistic); J gets 16. Headroom: 2-3 pairs.
- All within-budget pairs with |macro d| > 0.5 (the ordering a search needs):
| budget | ceiling (perfect metric) | J |
|---|---|---|
| 4.548 | 0.92 | 0.60 |
| 5.155 | 0.88 | 0.31 (below chance) |
| 5.357 | 0.84 | 0.88 |
| 5.762 | 0.83 | 0.45 |
- Selection value of closing that gap: best-of-panel minus s0le = +1.28 (5.155) and +1.07 (5.762) macro points, about 2.3-2.5 SE. Modest but real.
So the answer to "so what": the gap is real and measurable at 3 of 4 budgets. J orders the ALTERNATIVES badly even where its own pick is good. A better metric is worth up to ~1.1-1.3 points at the budgets where J fails. That is the whole prize on this panel.

## Decision
Keep searching, but only under a changed process. The old process judged on vs-s0le pairs, where J is already near the ceiling (16 / 18.4). There almost no metric can show a gain, and passing on 1-2 pairs is luck. 25 failures are partly a yardstick artefact and partly real.

## How to find (process; each step would have stopped earlier failures sooner)
1. Judge on all-pair concordance per budget, against the ceiling and against J, with item-bootstrap CIs. The target is the 5.155 / 5.762 / 4.548 gap, not the 19 vs-s0le pairs.
2. Separate DISCOVERY from CONFIRMATION. The 40-config panel has now judged ~25 metrics, so a pass there is a multiple-comparison winner. Any pass must be confirmed on a FRESH panel: new configs at the same budgets from a sampler that is not a metric's argmin, verdicts run after the metric's predictions are frozen. Cost: about 1 A100-h per config for HELMET-200 + LB16K.
3. Theory before measurement. A candidate must state which structural difference between configs it says the benchmark utility is sensitive to, and predict the SIGN on the existing causal swap pairs (icswap / icctl / jkswap) before any panel number is seen. Those swaps are cheap, interpretable, and already measured.
4. Closed-list check before any GPU (grep PROJECT.md). The independent Codex rounds re-proposed closed readings 3 times.
5. Cross-model at confirmation (Llama), since the procedure must be one for all models.
First step (Observation / Gap / Hypothesis / Falsification / PoC):
- Observation: at 5.155, J orders the panel's alternatives below chance (0.31) while ordering vs-s0le pairs well; the alternatives span metric-argmins of different metrics (different allocation types).
- Gap: no record of WHICH composition axis (attention W / MLP W / K / V bits, keep) J misorders at 5.155. MAD found weights-vs-cache at <= 5.155 on calibration families, but never on the verdict panel.
- Hypothesis: the panel's misordered pairs at 5.155 and 5.762 differ mainly along one composition axis, and J's error sign is consistent along it.
- Falsification: if misordered pairs show no consistent axis (sign agreement <= 60 % on every axis), J's error is not structural and a theory-first metric has nothing to aim at.
- Minimal PoC: zero GPU. Composition of the 40 panel configs (from archs.csv) x the J-misordered pairs. Prediction: attention-W bits, with J under-pricing them, consistent in >= 75 % of misordered pairs at 5.155.
- Caveat: this uses verdict data to choose a DIRECTION, which is benchmark targeting unless the confirming test is fresh (step 2).

## Red team on myself
- The ceiling is a plug-in estimate (observed |d| treated as truth), so the real ceiling is lower and J's gap smaller.
- 1.1-1.3 points at 2 of 10 budgets may not justify weeks of GPU. The honest alternative is to stop and report J with uncertainty.
- Step 3's "direction" mining from the verdict panel is exactly what Codex called benchmark targeting in R8. Only the fresh confirmation panel keeps it honest, and that costs ~40 A100-h.
