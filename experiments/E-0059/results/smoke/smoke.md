# E-0059 smoke (exec_1, 2026-12-09 04:54-05:01, GPU 0, local gs15 container)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0059, __pycache__ removed):
`8c9aa346fdcdf86bc399c8205a3f6cb51dd4cb95bfa4f18bac1bddcad2cd7981`

## Sanity tests (results/smoke/sanity.json; code/sanity59.py)
| test | expected | actual | tolerance | pass |
|---|---|---|---|---|
| base3 + BF16 restore of ALL 186 decoder linears vs BF16, logits at the last question token, 4 prompts (mk59101-0/1, s59001-0/1) | 0 | max abs d = 0.0 on all 4 (base3 alone: 10.9-13.1) | <= 1e-3 | yes |
| byte accounting spike / fisher / rand extra bytes over base3 | equal | 26,214,400 / 26,214,400 / 26,214,400 B (diff 0) | < 1 group (80 B) | yes |
| ref vs BF16 accuracy on the 100 MK-NIAH items | within 3 pp | measured in the full run (pass 1), see report | 3 pp | (full run) |
| RTN relative weight error (all decoder linears) | - | 8-bit 0.0064, 3-bit 0.227 | - | info |

## Smoke through the production scorer (2 MK-NIAH 16K + 2 lookup 8K items, every arm)
Arms bf16, ref, base3, base2, spike, fisher, rand (restore arms from results/smoke/arms_b3.json, built from a 2-prompt
BF16 Fisher smoke, results/smoke/fisher/; the full run uses the 32-prompt base3 Fisher). Rows: results/smoke/rows_*.jsonl.
per_unit.jsonl (56 lines: 4 items x 7 arms x {correct, wrong_record}, by = {task, decile}) and metrics.json written.

`python scripts/score.py experiments/E-0059 --results results/smoke`:
```
"verdict": "none", "problems": ["no ```predictions block with rows in prereg.md"], "lock_ok": true, "units_required": 100
```
Expected: the prereg is a feasibility check with no predictions block, so there are no win / kill rows to show.

Smoke accuracies: MK-NIAH bf16 / ref / base3 2/2, base2 0/2, spike / fisher / rand 2/2; lookup bf16 / ref 2/2,
base3 1/2 (s59001-0 answered ' 11.'), base2 0/2, spike 1/2 (wrong_record ' wet robin.'), fisher 2/2, rand 1/2.

## Known-answer contrast
Item s59001-0 (lookup 8K): ref correct, base3 malformed, spike wrong_record, fisher correct (' **fancy salmon**.',
case-preserving rule strips '*' at the ends), rand malformed; s59001-1 correct in every arm except base2.
Registered quantities, by hand: gap = acc(ref) - acc(base3) = 1.0 - 0.5 = 50 pp with ref_only = 1, base_only = 0;
recovery(arm) = (acc(arm) - acc(base3)) / gap -> spike (0.5-0.5)/0.5 = 0, fisher (1.0-0.5)/0.5 = 1.0, rand 0;
spike-vs-fisher discordant = 1 (fisher only). aggregate59.py output (results/smoke/aggregate.out): gap_pp 50.0,
ref_only 1, base_only 0; recovery_spike 0.0, recovery_fisher 1.0, recovery_rand 0.0; spike_vs_fisher
{x_only 0, y_only 1, discordant 1}. Sign and size match.
