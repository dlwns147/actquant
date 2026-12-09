# E-0065 smoke (code hash df6f506069b79fb6b0fa0dc3d54804f0bb375bbf7ad05d04e4dd772af67567dc)

## Sanity / known-answer tests (code/known_answer.py -> known_answer.json; all_pass = True)
| test | expected | actual | tolerance | pass |
|---|---|---|---|---|
| A log(sinh a/a) stable form vs float64 direct, a in [1e-5, 40] | 0 | max abs err 7.1e-15 | 1e-9 | True |
| B KIVI-2 K error / (step/2), step = k_step (= e61.fq_masked's step), left-pad masked | <= 1 | 1.0044 | + bf16 output rounding (2^-8 relative) | True |
| C Jensen bias, synthetic row (4 groups, outlier channels, large a), MC 400k draws vs exact form | z = 0 | max abs z 0.75 (group biases MC [5.953, 7.659, 7.257, 5.69], exact [5.935, 7.647, 7.238, 5.696], Taylor [7.829, 11.082, 10.381, 7.821]) | abs z < 4 | True |
| D exact correction recovers planted bias: log E[exp(s^-b)] - s | 0 | [0.0179, 0.0128, 0.0187, -0.0058] | 4 MC se (se ~0.02-0.03) | True |
| E biased_sdpa attention mass per group vs float64 reference (kv2_taylor / kv2_exact / fp_inject) | 0 | 0.0011 / 0.0011 / 0.0020 | 1e-2 (bf16 mask) | True |
| F biased_sdpa with forced zero bias vs transformers sdpa | 0 | 0.0 | 2e-2 | True |
| G Hadamard H H^T = I; K bytes / token / kv-head kivi2 vs rot2 | 0; equal | 0.0; {'kivi2': 96.0, 'rot2': 96.0} | 1e-5 | True |

## Known-answer contrast (E, planted steps, batch 0 head 0)
Planted per-group bias b (Taylor) = [0.0029, 0.0167, 0.0615, 0.1321] for groups 0-3 (window b = 0).
Registered effect: the log mass ratio group/window moves by sign * b relative to FP (correction sign -1, injection +1).
Measured shift: kv2_taylor [-0.0016, -0.0133, -0.0589, -0.1289] (expected ~ -b), fp_inject [0.0028, 0.015, 0.0639, 0.1326] (expected ~ +b);
max abs deviation from the float64 reference shift: 0.0049 / 0.0061 (tolerance 0.05). Sign and size as the formula predicts.

## Production smoke (code/smoke.sh, run E-0065-smoke, GPU 0): 2 dev items x 256-token cap, 7 arms greedy + kv16 / kv2 sampled
All 9 runs rc 0; first token divergence vs kv16 greedy (items 194, 217): kv3 [95, 77], kv2 [2, 19], kv2_taylor [2, 19]
(vs kv2: [152, 152]), kv2_exact [2, 19] (vs kv2 [214, 152]), fp_inject [2, 45], rot2 [2, 19]; sampled kv2 vs kv16 [26, 25].
Every arm changes the tokens; the correction arms differ from kv2 (the bias path is active).
finalize.py -> results/smoke/per_unit.jsonl (4 metrics x 9 groups x 2 units, by = arm, decoder), metrics.json.
`python scripts/score.py experiments/E-0065 --results results/smoke`: verdict "none", problems ["no ```predictions block
with rows in prereg.md"], lock_ok true. Expected: this prereg is a feasibility check with no win / kill rows.
