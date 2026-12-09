# E-0073 smoke (exec_1, 2026-12-09)
Run E-0073-smoke (GPU 4, rc 0, 1796843653): tf73.py bucket 0 cut to 2 closing traces (ids 41 c=424, 4745 c=642) + 1
trace open at the cap (donor), K=2 donors; T = 643 forced steps; every option type; analysis73.py + known_answer.py on it.
Code hash (find code -type f | sort | xargs sha256sum | sha256sum, in experiments/E-0073), after the smoke: 
373216cc0c9196b2a1480ad54249e001afb4584a274ddb54b6ce116e4df75075. tf73.py (the runner) is byte-identical to the smoke run;
after it only analysis73.py (outputs.jsonl writer added), known_answer.py, launch.sh, finalize.sh, launch_one.sh were
added / changed, and analysis73.py + known_answer.py were re-run on the smoke outputs with the current code (rc 0).

## Sanity tests (expected / actual / tolerance)
| test | expected | actual | tol |
|---|---|---|---|
| fp2 (identical rerun of the BF16 forced decode) | S_stop dlogp = whole_dnll = 0 | 0.0 / 0.0 (max abs dlogp 0.0) | exact |
| st:none:rtn8, st:none:pace48, st:none:ggapw (gating with an empty layer group, incl. PACE's int8 k/v buffer) | = fp | 0.0 everywhere (nll mean 0.24511127 = fp) | exact |
| fpsf (BF16 single forward) vs fp (BF16 forced decode), mean NLL | equal up to kernel numerics | 0.245097 vs 0.245111 | 1e-3 |
| KL floor (fp16 storage of fp's distribution) | ~0 | s_ord_kl of fp2 = 1.3e-5 | < 1e-4 |
| W swap: w:0:attn:3, w:1:gdn:4, w:3:mlp:3 change the forward | NLL != fpsf | 0.24670, 0.24668, 0.25730 vs 0.24510 | - |
| score.py --results results/smoke | runs, lock_ok | verdict "none"; problem "no predictions block" (feasibility prereg, as E-0067); lock_ok true | - |

## Known-answer contrast (results/smoke/known_answer.log): KNOWN_ANSWER PASS
Option bias:1.0 lowers the </think> logit by d = 1 at every step. Predicted per trace from fp's p alone:
dlogp(c) = d + log(1 - p + p e^-d); margin drop = d exactly; S_ord ~ 0 (forced tokens are not </think>).
- trace 41 (p = e^-2.285 = 0.10): predicted 0.9335, measured 0.9336; trace 4745 (p = 0.998): predicted 0.0039, measured 0.0039.
- margin drop 1.0 / 1.0 (expected 1.0). Registered difference S_stop - S_ord: predicted 0.4687, measured 0.4688 (S_ord 0.00000).
- Knapsack toy (3 components, cap 8): pick {a: hi, b: lo, c: mid}, cost 1.5 = the known optimum.

## Per-step cost at bs 3 (T = 643): s/step
fp .033 | rtn8 .037 | ef8 .038 | pace48 .042 | gga-rtn .064 | gga+pw-rtn .129 | st:0:rtn8 .034 | st:0:pace48 .038 |
st:0:ggapw .060 | kv:i:b .033 | W options: single forward, 0.23-0.39 s per 1,793 tokens. Peak 10 GiB.

## Smoke values (2 traces; not results)
results/smoke/metrics.json, per_unit.jsonl (432 lines), outputs.jsonl. E.g. st:0:rtn8 S_stop dlogp +0.144, S_ord dnll +0.008;
w:3:mlp:3 +0.234 / +0.006; kv:0:2 -0.045 / -0.001.
