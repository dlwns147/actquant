# E-0181 F5 frozen rule (written before any generation of this run)

Question: after the prefill-codec fix, is the cheap quad codec R2H non-inferior to quad on long-output tasks?

Prefill-fix verification (done before this file, 0 generation tokens of the F5 set): stage/join check on 8 Zebra items (prompts 854-1025 tokens, 7-9 prefill pieces, 192 layer checks): join_values 64,356,352, join_differ 0; decode differ 0; step_big 0; enc_stage_differ 3 of 210.5 M (boundary roundings of the reciprocal-product division).

Arms (same engine, same MF 512, same plan, same item order, same seeds, one run per (arm, task, seed)):
- R2H: engine dir eng_R2H, E181_CODEC=r2h (R2H on prefill piece ends, prompt end and decode), E170_DM=1.
- quad: engine dir eng (E-0171 retained kernel), E181_CODEC unset, E170_DM=1.
Both: plan HX1017 (E-0169/p4/PLANS/HX1017.pt), E169_CHUNK=128, E126_BP=0, cap 16,384, MF 512, scorer score177.py.
Items: 730 MATH (E-0178 conf/math730.json) and 546 ZebraLogic (E-0169/p3/items_final/ZEBRA_MANIFEST169.json). Seeds 162001 and 162002 (score177 labels them 172001/172002). 8 runs total. Quad rows are NOT reused (rerun on this engine); a comparison to the E-0178 rows is reported only as a side check.

Outcomes per task: (1) accuracy; (2) cap share (hit_cap); (3) finished accuracy (accuracy among non-capped rows, pooled over seeds); (4) Zebra only: solution retention among finished = share of non-capped rows whose answer after </think> contains a parsed 'solution' object (score177 `parsed`).

Margin from measured data: earlier paired 930-item MATH set (R2H vs E-0178 HX1017 quad, 200 PoC + 730 extended, seed 162001): mean diff +1.61 pp, SD of item differences 40.28 pp, paired SE = 1.321 pp (experiments/E-0181/se930.json). Non-inferiority margin delta = 2 x SE = 2.64 pp, used for all outcomes and both tasks.

Statistic: item-paired bootstrap clustered over seeds: resample items with replacement (both seeds of an item travel together; per-item value = mean over the two seeds, ratio statistics for finished-only outcomes use pooled finished rows of the resampled items), 10,000 resamples, numpy default_rng(0), per task, 95 % two-sided percentile CI of R2H minus quad.

Decision (per task):
- Non-inferior: the lower CI bound of accuracy diff > -2.64 pp AND of finished accuracy diff > -2.64 pp AND, for Zebra, of solution-retention diff > -2.64 pp AND the upper bound of cap-share diff < +2.64 pp.
- Inferior (reject): the point estimate of accuracy diff < -2.64 pp, or any outcome above fails with its CI wholly beyond the margin.
- Otherwise inconclusive; reported as such, with no adoption.
R2H is adopted only if both tasks are non-inferior. Single-run checks (kernel digests, replay) are not re-decided here.
