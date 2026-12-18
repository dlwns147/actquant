# E-0144 — First test of C-0172 (Eq. 8 state cost at the K3 KV operating point vs clean), 7 MB

status: done (probe p1; stopped at step 0 by the brief's `Stop if`)

## Answer
**Same recipe in practice; clean Eq. 8 ships.** OP-Eq8 and clean Eq. 8 give a different state width on 4.2 % of heads (draw s0) and 3.3 % (s1), both under the 20 % stop line. No accuracy runs, so the go / retire rule on accuracy was not evaluated.

## Against the Prediction
| Item | Predicted | Rival (straight-through = clean Jacobian on a K3 path) | Measured |
|---|---|---|---|
| Widths changed vs clean | >= 20 % | < 20 % | 4.2 % (s0), 3.3 % (s1): **differs from Prediction** |
| Bits move from layers 0-11 to 12-23 | yes | - | same sign, tiny: -0.013 / +0.021 bit (s0), -0.008 / +0.016 (s1) |
| OP - clean accuracy | >= +3 pt | within +-3 | not measured |

## Per draw and layer band (heads with a different width)
| Pair | All | Layers 0-11 | Layers 12-23 |
|---|---|---|---|
| OP vs clean, s0 | 32 (4.2 %) | 20 | 12 |
| OP vs clean, s1 | 25 (3.3 %) | 17 | 8 |
| PW-aware vs clean, s0 | 39 (5.1 %) | 25 | 14 |
| OP vs PW-aware, s0 | 49 (6.4 %) | 31 | 18 |
| clean s0 vs s1 | 61 (7.9 %) | 37 | 24 |
| OP s0 vs s1 | 62 (8.1 %) | 36 | 26 |

- Per-head K3 / clean cost ratio, median by layer band: 1.00-1.17 at widths 2 and 4. The p73 shrink (x0.15-0.30 in layers 0-11, finite-difference JSD) does not appear in the first-order gradient cost. This does not explain p73 and does not show it was a harness artifact.
- The plain clean recipe (DB7) is not PW-aware, so the PW-aware rival was built on s0.
- Cap-hit rate: not applicable (no generation arms).

## Limits
- The stop is a width-fraction rule, not proof of equal accuracy: an earlier 2-of-96-group difference gave -2.7 / -4.0 pt (p40/p41).
- Calibration model is BF16 Qwen3.5-4B, as for P52DB7. The PW-aware arm is our implementation of GGA App. B.3 without fixed fp16 pivots.

## Checks
- (a) clean s0 reproduces P52DB7's widths on 100 % of heads.
- (b) K3 codes in the calibration forward are bit-equal to the step-by-step decode kernel on all 8 attention layers (`results/check_kv.log`).

Details (Korean), width histograms, resources, cleanup: `results/probes/p1.md`.

## Calls
- 2026-12-18 p1 (Sonnet): wrote `code/`, `results/`, `jobs.jsonl`, `report.md`; no file changed outside `experiments/E-0144/`. About 0.9 GPU-h. One 16-request accuracy smoke of the existing P52DB7 plan ran before the stop was known (environment check, not used in the decision).
- 2026-12-19 p2 (Sonnet, CPU): K3-priced Eq. 8 on the 21 locked plans: Spearman K3 - clean +0.045 [+0.005, +0.109] on s0, -0.005 [-0.021, +0.006] on s1 -> mixed, unresolved, no variant (clean s0 reproduces 0.638). Details `results/probes/p2.md`.
