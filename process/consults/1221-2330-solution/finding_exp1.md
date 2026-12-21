# E-0185 finding: Exp 1 forced removal, Exp 0 decomposition, plan-level test

Setup: Qwen3.5-4B, AWQ W4, KIVI K3 g128, PW-S8, HX1017 + quad dither (6,997,856 B). Prereg v2.1 (results/prereg.md); scoring code
code/ana185.py (exp1), code/decomp185.py, code/fceil185.py; outputs results/exp1.json, decomp.json, fceil.json, g0qd.json, exp0.json.
All CIs: bootstrap over histories (paired), 95 % percentile.

## 1. Exp 1 forced, T window (40 capped HX1017 MATH histories, t_b = 1024, W = 256 writes)

Readout: dKL(arm) = KL(EX || R0) - KL(EX || arm), mean per step over the window. EX = exact state; R0 = deployed.
Every removal arm removes the same energy per write and head: 3.2 % of ||E||^2, rank 8 of 128. Energy matching passed (within 5 %).

| arm | dKL | note |
|---|---|---|
| F (all of E) | 0.0205 [0.0176, 0.0239] | R0 level 0.0211 |
| X (oracle top-8 of future-read Omega) | 0.0178 [0.0150, 0.0210] | 87 % of F |
| Xw (unread directions) | -0.0000 [-0.0008, 0.0006] | |
| R (random) | -0.0013 [-0.0030, 0.0011] | |
| O (random, complement of V) | -0.0007 [-0.0018, 0.0005] | |
| V (causal: top-8 of the last 64 queries) | -0.0012 [-0.0042, 0.0021] | |
| X_1 (first write only) | -0.0006 [-0.0023, 0.0007] | |

- Frozen mechanism verdict: **SUPPORTED**.
  - X - R = +0.0191 [0.0167, 0.0216]; X - Xw = +0.0178 [0.0150, 0.0212].
  - (X - R) / F = 0.93 [0.83, 1.01].
- Engine floor: X - FLOOR = +0.0112 [0.0091, 0.0137]. The FLOOR arm is an eps 1e-3 perturbation, level 0.0066.
- The D-channel arms are an idealised linear intervention (decision C). At X's effect size, the g0qd codec-path gap is 0.0023, about 8x smaller.
- In-codec fold (error feedback through the real codec re-encode; primary readout, vs its own control FBZ):
  - FBX: +0.0154 [0.0129, 0.0184] = 78 % of FBF (0.0197).
  - FBX - FBR: +0.0159 [0.0138, 0.0181]. FBX - FBXw: +0.0153.
  - FBV: -0.0001. FBZ vs R0: +0.0004 [-0.0003, 0.0012].
- Timing: one write is not enough. X_W - X_1 = +0.0183. Removal must happen at every write of the window.
- Layer groups, X - R:
  - G0 (layers 0-4): +0.0019.
  - G1 (5-9): +0.0042.
  - G2 (10-14, holds J = 11, 12, 14): +0.0091.
  - G3 (15-19): +0.0054.
  - G4 (20-23): +0.0031.
  - The group sum (0.024) is close to the whole (0.019).
- **Prediction failed: the causal basis V does not carry the effect.**
  - V - R = +0.0001; V_W - V_1 = -0.0009. causal_adequate = false.
  - V_G4 is harmful: -0.0043 [-0.0062, -0.0020].
  - So the frozen free-arm gate is NO-GO (free arms are also held by review 1221-2145).

### Caveat: the manipulation check read_frac

read_frac = sum ||dE^T g||^2 / sum ||E^T g||^2 over the 64 recorded future reads. It is **not** the share of read error removed:

- After removal the read error is ||E^T (I - P) g||^2.
- The reduction equals ||E^T P g||^2 plus a cross term, 2 <E^T P g, E^T (I - P) g>. The cross term is ignored here.
- V shows read_frac 0.93 (above 1 in G4) with no KL effect. X shows 0.80.

The KL arms are the valid readout. The read_frac values should not be read as captured damage.

## 2. Exp 1 forced, struct stratum S (15 capped HX1017 JSON histories, t_b 1024; n = 15)

S replicates T:
- X: 0.0159 [0.0141, 0.0178] of F 0.0191, rel 0.97 [0.91, 1.03].
- X - R: +0.0185. X - Xw: +0.0153.
- Fold FBX: +0.0121 [0.0105, 0.0140]. FBX - FBR: +0.0153.
- G2 again carries the largest share: X - R +0.0092.
- Causal V is harmful:
  - V_W: -0.0079 [-0.0115, -0.0040].
  - V - R: -0.0054 [-0.0096, -0.0009].
  - FBV: -0.0072.

## 3. Exp 0 (16 calibration histories x 1536 tokens): read energy vs loss relevance

Target 1 is the read-energy oracle: the residual seen by the next 64 reads. Target 2 is the Fisher-weighted oracle (S = 2 VJP samples).
Spearman correlations:

| | e2 | omega | causal | ev8 |
|---|---|---|---|---|
| oracle, across heads within width (frozen A) | 0.839 | 0.919 | 0.953 | 0.875 |
| oracle, within layer x width (W) | 0.758 | 0.828 | 0.893 | 0.801 |
| oracle, across layers (L) | 0.734 | 0.895 | 0.934 | 0.752 |
| Fisher, A | 0.386 | 0.401 | 0.338 | 0.357 |
| Fisher, W | 0.590 | 0.583 | 0.570 | 0.570 |
| Fisher, L | 0.195 | 0.083 | 0.001 | 0.122 |

- Frozen CAUSAL_CAPTURES = TRUE: causal - e2 (A) = +0.114 [0.112, 0.115].
- Against the Fisher target, causal is worse than e2: A -0.048 [-0.054, -0.042]; W -0.020; L -0.194.
- Fisher noise-ceiling proxy: split-half over the two G samples, Spearman-Brown corrected, on the windowed G factor.
  - W: 0.945 (direction) / 0.977 (norm). L: 0.977 / 0.983.
  - The ceiling is above 0.8, so by the coordinator's rule the Fisher failure **stands**. It is mainly an across-layer failure.
- Caveats:
  - The across-layer part depends on the per-layer Fisher scale sc. That scale assumes the engine output o equals the HF norm input; this is not verified numerically.
  - The proxy covers only the G factor, not the read direction.
- Codec gain (median per head, no CI):
  - 2-bit heads: 6.6 at eps 0.01 and 2.2 at eps 0.1. Heads at 3-8 bits: 1.0-1.5.
  - J vs non-J at 2 bits: codec gain 5.6 vs 6.7, read visibility 1.9x higher in J, oracle 4.3x higher in J.
  - Across heads, codec gain anti-correlates with read visibility (rho -0.45).

## 4. Plan-level rejection test (rule frozen before computing)

Prices per head come from Exp 0 at the HX1017 width b0. They are scaled to other widths as e2(b) = e2(b0) 4^(b0 - b), times the per-head ratio P / e2.
dC is computed for the E-0184 exchanges.

The pass rule: dC(W+) < dC(Wc); Wq03 and Weq lie between W+ and Wc; donor cost of Weq46 > donor cost of Weq03.

**No price passes.** The history-bootstrap pass share is 0.00 for e2, omega, causal, Fisher and oracle.

| price | dC(W+) | dC(Wc) |
|---|---|---|
| e2 | -0.42 | -5.66 |
| omega | -7.5e-6 | -1.1e-4 |
| causal | -1.7e-4 | -7.9e-3 |
| oracle | -1.3e-4 | -4.8e-3 |

- Every write-time price rates Wc (layers 17-23 upgraded) as the larger cost cut. E-0184 measured the opposite: W+ +33.3 pp rescue, Wc null.
- The Fisher price gets W+ < Wc and the donor order right (Weq46 +0.0040 > Weq03 +0.0032). It fails because Wq03 (+0.0144) and Weq (+0.0048) lie above Wc.
- The sensitivity variant (per-layer empirical width medians) is confounded by the plan's own allocation (it gives dC(W+) > 0), so it is not informative.

## Reading

- The damage of a quad write is carried by the small part of its residual that future queries will read. That part is the top 8 of 128 directions, 3.2 % of the energy, 87 % of the KL effect.
- The damage must be removed at every write and concentrates in layers 10-14. It holds through the real codec (fold).
- The obvious write-time estimate of that direction, the subspace of recent queries, does not find it. It is harmful in layers 20-23.
- Write-time prices built from residual energy, static omega, causal read energy or the sampled Fisher misrank the E-0184 equal-byte exchanges.
- Open: whether the future-read subspace is a stable per-head property. This is the CPU diagnostic stab185 (frozen 12-21), running now.

## Corrections after check c1 (all taken, 12-21)

1. **The fold arms are not energy-matched.**
   - Removed energy as a share of residual energy:

     | arm | T | S |
     |---|---|---|
     | FBX | 4.10 % | 4.08 % |
     | FBR | 3.33 % | 3.32 % |
     | FBXw | 3.27 % | 3.27 % |
     | FBV | 4.13 % | 4.01 % |

   - FBX removes 23 % more than FBR, beyond the 5 % gate. Cause: each fold arm derives its target from its own re-encoded residual. The scorer's matching gate covered the direct arms only.
   - So FBX - FBR and FBX - FBXw do **not** show in-codec directional specificity.
   - What remains is FBX > FBV at similar energy: +0.0155 (T), +0.0193 (S).
   - A matched-energy fold replay with one shared per-head budget settles this. It is frozen in log.md before it runs.
2. **The '8x the g0qd codec gap' line is withdrawn.**
   - X's effect (0.018) is below the smallest calibrated control KL (0.049). np.interp therefore returned the endpoint gap (0.0023) for every arm.
   - The codec-path discrepancy at X's effect size is unknown. The g0qd verdict stays UNRESOLVED.
3. **Timing is narrowed.** Only the first-write and full-window schedules were compared. The result is that repeated correction beats one write (X_W - X_1 +0.0183 [0.0154, 0.0218]). Whether every write must be corrected is open.
4. **The plan-level rejection holds under the assumed width scaling (4^db) only.** The test does not separate the price from the cross-width extrapolation.
5. **Within-head temporal ordering is also limited** (Exp 0 mode B).
   - Against the oracle, causal - e2 = +0.034 [0.028, 0.040].
   - Against the Fisher target, causal - e2 = -0.032 [-0.038, -0.027].
   - The cross-head rho of 0.953 gives limited guidance about which writes to correct.
6. **The G-group sum exceeds the whole-window contrast.** On T the group X - R effects sum to 0.0237, 24 % above the whole. Additive attribution to groups is uncertain.
7. **Reproducibility.**
   - code/decomp185.py, fceil185.py and stab185.py are archived in code/ and runs/r40.
   - The first decomp run did not save per-history values. A rerun that dumps them is recorded in log.md.
