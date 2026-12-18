# E-0150 p1 — predictive validation from records: how well did each existing cost model predict the measured effect of the plans / exchanges it ranked?
Basis: committed process/directives.md D-142 (user 12-18 17:5x: "if you modeled it, check whether it predicts well") and process/goal_sources.md G-85.
Differs: records-only retrodiction; every forecast used here was computed BEFORE its measurement (costs tables / DP plan scores written before the decode or JSD run) and is not refit.
Already measured: see Data; E-0147 p2 (one state exchange, Eq. 8 order vs paired TV: tie).
Grounding: none — validation of existing models (D-142).
Analysis: a cost model "works" for allocation if its predicted ordering of equal-byte plans/exchanges matches the measured ordering beyond chance and its predicted magnitudes are calibrated.
Derivation: cak1 (ranking certified only for KV 3-4 / state 6-8 bit); no new derivation.
Feeds: Math target (state and KV cost models) — the first held-out accuracy numbers for the incumbent (GGA Eq. 8) and our models.
Prediction: none (retrodiction).
Stop if: fewer than 10 forecast/measurement pairs exist for every model -> report the inventory only.
Executor: sonnet. CPU only, <= 45 min. Never search the filesystem: take paths only from experiments/E-0128/report.md (results/p8/pairs_pred.json, results/p8/tables.md, summary.json, acc_pairs.md, results/dp/v0/plans, unit costs of the 529 unit plans, p51-p70 cells), experiments/E-0138/report.md (2K / 4K cost tables, p4 exchange reversals), experiments/E-0144/results (costs.npz, plans), experiments/E-0147/report.md, experiments/E-0139/report.md and their results folders.
Work:
 1. Inventory: for each model that produced a forecast before a measurement — (a) GGA Eq. 8 2K gradient costs (state, per head/group x width), (b) measured unit/group JSD costs summed (p51-p66, p65), (c) cak1 sum + cross terms where computed, (d) the GGA+PW rule, (e) KV costs used in the joint DP — list the forecast/measurement pairs available: plan-level (predicted total cost vs measured whole-plan JSD and/or MATH dev accuracy), pairwise (predicted order of two equal-byte plans vs measured order), unit-level (unit cost vs unit JSD).
 2. Scores per model and per regime (state 2-4 bit vs 6-8 bit; KV 2 vs 3-4 bit; memory budget): Spearman rank correlation with bootstrap 95% CI; pairwise sign accuracy (share of equal-byte pairs whose predicted better plan was measured better, ties within the measured SE counted apart) with a binomial CI; calibration slope of measured vs predicted (log-log) and the over-prediction ratio. Compare models on the SAME pairs.
 3. Show the failures: the 5 worst-predicted pairs per model with their bit widths and budgets.
Results (decided before the run): a model with sign accuracy CI above 0.5 and Spearman CI above 0 in a regime "predicts" there; otherwise "not shown" for that regime. Report every regime, never the average alone.
Write results/probes/p1.md (Korean, answer first: a table model x regime) + report.md. Commit only experiments/E-0150. Clean temp files.
