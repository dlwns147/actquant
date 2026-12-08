# E-0053 smoke (feasibility check; no full run)

Code hash (in experiments/E-0053, all of code/ after the final edit): see report.md. The smoke jobs ran labelset_smoke.py unchanged since launch (jobs.jsonl code_rev bb57260a4856 = code/ at launch: labelset_smoke.py, count_discordant.py, smoke.sh).

## Sanity test (prereg): re-derived counts vs CHARTER §6 / archive (exact)
| quantity | source | expected | actual | tol | ok |
|---|---|---|---|---|---|
| TREC coarse acc, knapsack 5.155 and 5.762 (175 unique q, R17 L40S map0) | CHARTER §6 / E-0002 | 0.789 / 0.789 | 0.7886 / 0.7886 (138/175) | exact count | yes |
| TREC coarse acc, FP16 (same) | CHARTER §6 | 0.680 | 0.6800 (119/175) | exact | yes |
| ICL 4 tasks at 5.762, knap-only vs s0le-only correct, A100 HELMET-200 | CHARTER §6 "38 vs 5" | 38 / 5 | 38 / 5 unique questions (42 / 5 rows, duplicates counted) | exact | yes (unique-question count) |
| s0le:6 / s0le:3 TREC coarse acc (R17) | E-0002 report | 0.680 / not stated | 0.680 / 0.743 | exact | yes |

## Label-set scoring smoke (code/labelset_smoke.py; runs E-0053-smoke-fp16-s0le6 GPU0, E-0053-smoke-knap13 GPU1; rc 0)
3 arms (fp16, finals:13, s0le:6) x 12 items (3 per ICL task; the first discordant 5.762 items in index order), real prompt +
content-free prompt (same training-split demos, question -> "N/A"), every label of the item's label set scored on the 16K
real-cache path (prefill once, deep-copied cache per label). Prompt hash = stored run: 36/36. Peak memory 32.5 GiB.

| arm | constrained argmax = stored R17 L40S prediction | = stored A100 prediction |
|---|---|---|
| fp16 | 12/12 | 2/2 (A100 FP16 has 50 rows only) |
| finals:13 | 11/12 | 12/12 |
| s0le:6 | 9/12 | 10/12 |

Cost per item (real + content-free prompt, all labels): trec_coarse (6 labels) 2.6-2.9 s, trec_fine (50) 8.1-8.3 s,
banking77 (77) 11.5-11.8 s, clinic150 (151) 21.2-21.5 s; model build 12 s per arm. Labels are 1-3 digit strings = 1-3 tokens + stop
(sum and length-normalised mean recorded; their argmax differed on 1/36 items).

## Known-answer contrast (code/smoke_analyze.py)
Item fp16 icl_trec_coarse i=45: add delta = +50 to label "0" in BOTH the real and the content-free label scores.
Contextual calibration (Zhao 2021, log p_c - log p_cf_c, renormalised) predicts: raw argmax moves to "0", calibrated scores
change by exactly 0. Actual: raw argmax "2" -> "0" (expected "0"); max |change| of calibrated log-probs 5.3e-15 (expected 0,
tol 1e-9). PASS. (First run of the check FAILED, 7.93: the check compared calibrated scores before renormalisation; the
definition renormalises. Fixed in smoke_analyze.py; scorer outputs unchanged.)

## score.py
`python scripts/score.py experiments/E-0053 --results results/smoke` -> verdict "none", problems: ["no ```predictions block
with rows in prereg.md"] (feasibility prereg has no predictions block by design), lock_ok true.
