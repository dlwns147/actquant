**Keep the free-arm gate closed and continue the stable-subspace diagnostic.** The oracle effect is convincing in the linear intervention. The next question is whether a causal basis can recover it through the actual codec at matched energy.

The main obstacle is that the in-codec comparison does not satisfy the stated energy-matching criterion.

### What the evidence supports

| Recomputed comparison | MATH | JSON |
|---|---:|---:|
| X − R | +0.01910 | +0.01847 |
| X − Xw | +0.01781 | +0.01532 |
| (X − R) / F | 93.0% | 96.8% |
| V − R | +0.00011 | −0.00539 |
| FBX − FBR | +0.01585 | +0.01529 |
| G2, X − R | +0.00915 | +0.00923 |

These agree with the finding. The oracle effect survives both task strata, the recent-query basis fails, and G2 has the largest individual group effect. The T group effects sum to 0.02366, 24% above the whole-window contrast, so additive attribution remains uncertain.

Sources include `results/exp1.json:14–315,336–593,1241–1346,1749–1858` and `code/ana185.py:246–324`.

### What changes the interpretation

**1. The fold controls remove substantially less energy.**

| Removed / residual energy | T | S |
|---|---:|---:|
| X | 3.207% | 3.213% |
| R | 3.183% | 3.184% |
| FBX | 4.100% | 4.078% |
| FBR | 3.326% | 3.322% |
| FBXw | 3.273% | 3.269% |
| FBV | 4.127% | 4.009% |

FBX removes **23.3% more than FBR** on T and 22.7% more on S, exceeding the 5% tolerance in `results/prereg.md:72–86`.

The cause is visible in `code/hook185.py:394–437`. Each fold arm re-encodes its corrected state, computes its own residual, and derives the attainable target from that residual. The scorer checks matching only for the direct arms (`code/ana185.py:293–315`).

The fold result remains promising. FBX and FBV have similar aggregate energy, yet FBX exceeds FBV by 0.01550 on T and 0.01927 on S. This is the strongest existing evidence for directional specificity through the codec. The equal-energy random-control claim needs another measurement.

Sources: `results/exp1.json:803–849,979–1009,1029–1075,1205–1235`.

**2. The codec-gap estimate is outside its calibration range.** The smallest measured control KL is 0.04863, whereas X improves KL by 0.01777. `np.interp` returns the endpoint gap of 0.002297 for all these smaller effects (`code/ana185.py:275–279`, `results/g0qd.json:56–72`). The approximately eightfold ratio is arithmetic using that endpoint. It does not establish the discrepancy at X's actual effect size. The recorded g0qd verdict is UNRESOLVED.

**3. Timing establishes an advantage for repeated correction.** X_W − X_1 is +0.01833 [0.01541, 0.02182]. Only the first-write and full-window schedules were compared. The necessity of correcting every write remains open.

### Exp 0 and plan-level conclusions

The reported correlations, codec-gain summaries and Fisher ceiling calculations agree with the saved outputs. An omitted temporal comparison reinforces the direction of the finding. Within individual heads over time, causal improves read-energy ordering over e2 by only +0.03368 [0.02810, 0.03978], and worsens Fisher ordering by −0.03211 [−0.03772, −0.02714] (`results/exp0.json:37963–38046`). The cross-head correlation of 0.953 therefore gives limited guidance about which writes to correct.

The plan rejection also checks out numerically. Fisher donor costs are 0.001624 − (−0.002357) = 0.003981 and 0.000793 − (−0.002357) = 0.003150. Both Wq03 and Weq exceed Wc. All five recorded bootstrap pass shares are zero (`results/decomp.json:195–253`). The corrected E-0184 baseline preserves the W+ and Wc ordering (`../E-0184/results/d1/finding_d1.md:29–32`).

This rejects the tested prices **under the assumed width scaling**. It does not isolate whether the price or the extrapolation across widths caused the failure.

I could verify the saved summaries and recompute their comparisons. The per-history cluster outputs were unavailable locally, and `decomp185.py` was absent from both the investigation code directory and the r40 archive. Consequently, I could not independently reproduce the bootstrap distributions or audit the decomposition implementation. No experiments were run.

### Cheapest decisive next step

Finish the already submitted CPU diagnostic, with its frozen cross-task and leave-one-history-out evaluation. Its requested allocation is 0.6 hours (`log.md:136–139`). Treat capture as a screening measurement because it assumes isotropic residuals.

For the unresolved codec attribution, use a small forced replay with FBX, FBV, FBR, FBXw and FBZ sharing a common per-head attainable energy budget across their actual residuals. Start with eight existing histories per stratum and retain the original 256-write window. This costs 80 arm-history trajectories plus exact references and recording overhead. Expand only if the paired intervals remain inconclusive.

```text
learned: Future-read oracle correction recovers most forced-window KL damage in both strata. Recent-query correction fails. In-codec oracle benefit is substantial, but its random and unread controls remove less energy.
next: Keep free arms closed. Complete the frozen stability diagnostic and require matched-energy codec evidence before promoting a causal correction.
evidence: results/exp1.json:337–345,487–495,979–1009,1205–1235,1763–1789. T X−R = 0.019104 and (X−R)/F = 0.9299. FBX/FBR removed-energy ratio = 0.040998/0.033258 = 1.233. code/hook185.py:394–437 derives targets separately after re-encoding.
settle_by: One matched-energy forced fold replay, initially 8 T + 8 S histories × 5 arms × 256 writes, plus references. Require energy agreement within 5% and positive paired FBX−FBR and FBX−FBXw intervals in both strata. Passing supports codec directional specificity. Failure with adequate precision redirects work toward codec dynamics and correction magnitude.
verdict: problem
level: recomputed
```