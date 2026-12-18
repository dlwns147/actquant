# E-0151 p1 — frozen-forecast KV test on the E-0149 document: do cak1/kvl1 C, KVTuner e_o, DEFECT key weighting and a label-averaged gradient G predict the measured JSD of equal-byte K/V plans?
Basis: committed process/directives.md D-142 (user 12-18 17:5x: check whether each model predicts) + process/derivations/kvl1/review_1.md open A3 cheapest_check verbatim: "compute C for the two p1 plans on the p1 document and compare with 3.75e-3, 6.03e-3 and their difference +2.28e-3".
Already measured: E-0149 p1 (same document: JSD to bf16 KV K3V3 3.75e-3, odd-layer K4V2 6.03e-3, diff +2.28e-3 [+1.83,+2.76]e-3).
Grounding: none — validation of existing models (D-142); kvl1 known (cak1 cost on a narrower slice).
Analysis: each model maps a K/V plan to a predicted damage; the test is whether the forecast order and ratio match measured JSD on plans it was not fit on.
Derivation: kvl1 (known; cost C), cak1.
Feeds: Math target (KV cost model) — first frozen-forecast accuracy for our KV cost and the published rivals.
Prediction: each model's forecast is written to results/forecasts.json and committed BEFORE any new JSD is computed (step 2 commit precedes step 3).
Stop if: the forecasts cannot be computed for a model with the tools at hand -> drop that model and say why; do not substitute.
Executor: sonnet. One gs15 GPU (check `nvidia-smi --query-compute-apps` first; no co-location), <= 1.5 GPU-h. Never search the filesystem: document and replay code are named in experiments/E-0149/report.md and experiments/E-0149/code (run.sh, kv_*.json, jsd126 path); derivation formulas in process/derivations/kvl1/derivation.md and process/derivations/kmd1/earlier/cak1_derivation.md.
Work:
 1. On the E-0149 document (first 2,048 tokens as calibration only), compute per attention layer and K/V width {2,3,4} the model inputs: shadow residuals, one JVP for C, backward passes with 3 teacher-sampled label sets for G (average), KVTuner e_o (relative attention-output error), DEFECT query-energy-weighted key error.
 2. Freeze and commit forecasts (results/forecasts.json): for the two E-0149 plans and for 15 equal-byte exchanges around uniform K3V3 (each moves one layer's K or V up one width and another layer's down, bytes equal by the ledger; list fixed before step 3), each model's predicted damage on tokens 2,049-16,384.
 3. Measure JSD to bf16 KV on tokens 2,049-16,384 for the 15 exchange plans (reuse E-0149's K3V3 and K4V2 numbers recomputed on the same token range).
 4. Scores per model: sign accuracy vs K3V3 (binomial CI), Spearman over the 16 plans (bootstrap CI over 1,024-token blocks), forecast/measured ratio for the E-0149 pair. One document: say so.
Results (decided before the run): a model "predicts" on this document if sign accuracy CI lower bound > 0.5 and Spearman CI > 0; models whose forecasts coincide (C vs output-Fisher) are reported as one.
Write results/probes/p1.md (Korean, answer first) + report.md. Commit only experiments/E-0151. Clean temp files.
