status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0062

**Final (exec_3, 2026-12-09):** five full jobs ended rc 0: `E-0062-full-g3-12090729`, `-g4-12090729`, `-g0-12090732`, `-g1-12090732` and `-g6-12090734`. The PI added g0, g1 and g6 as shards.
- GPU time: 2.54–2.85 h per job, 13.6 GPU-h in total, plus about 1.2 GPU-h for r0 and the smokes. The cap is 16.
- Measured rate: 1.85 s per item on average (range 1.74–1.99).
- finalize.sh: 43 configs, 25,800 rows, 76,200 per_unit rows, complete. results/finalize.done lists the 5 run ids.
- score.py was run (verdict.json, descriptive only; not opened).
- Analysis: code/analyze.py (analysis only, run after the full run; it does not touch per_unit.jsonl) wrote results/analysis.json and results/analysis.md.
- Code hash now: 95346bc7ec1ffcfff1079c9b82add2fa666026c528c7fe94ad278bafa15cb889. It is d92835e5… plus analyze.py; the production files are unchanged.

*(Everything below "Milestones" up to "Breakdown and outputs" is the record from exec_1 and exec_2.)*

**Runs (r1, AWQ-table weights):** `E-0062-full-g3-12090729` (GPU 3, pid 157602) and `E-0062-full-g4-12090729` (GPU 4, pid 157689).
Both started 2026-12-09 07:29:59 UTC on gs15 (host 163f1ef530de, code_rev d92835e5a5132c69cc9e66406c1c3d77cb826cb4fdfc151dd2c6f6bfc841aa70).
They share one queue of 43 configs (FP16 plus 42 E-0022 configs) × 6 tasks × 100 P1 items, plus J for each config. Each config is claimed by one job.
Both jobs were writing rows after 70 s: fp16 on GPU 3, knap7 on GPU 4.
**Measured rate (r1 smoke, plus r0's full fp16 config):**
- config build from the table: 0.6–1.8 s, against 374–393 s for fresh AWQ in r0;
- items: 1.75–1.85 s each, so about 1,050 s per config;
- J (16 + 32 windows): about 31 s.

That makes about 18 min per config.
**ETA:** 43 configs over 2 GPUs is about 6.5 h, so the run should finish around 2026-12-09 14:00 UTC. That is about 13 GPU-h against the 16 GPU-h cap.
**When it ends:** run `bash code/finalize.sh`. It writes `results/finalize.done` only when all 43 × 600 rows and all 43 J are present. Then run `python scripts/score.py experiments/E-0062 --out experiments/E-0062/verdict.json`.

**Side-by-side caveat (r1):** the gs15-vs-A100 comparison now differs in two ways at once:
- the stack: gs15 tf5, RTX PRO 6000, against the A100 engine;
- the AWQ path: table here, against fresh `--w_method awq` calibration in E-0022.

Any gs15-vs-A100 difference therefore mixes the two effects. E-0060 keeps the stack-only anchor.

**r0 discarded:** the first launch (`E-0062-full-g3-12090700`, `-g4-12090702`) used fresh AWQ and was stopped by the PI (end lines "abandoned"). Its raw rows are in /SSD/actquant_rloop/E-0062/raw/discarded_r0/:
- fp16 (600 rows + J);
- knap7 (partial);
- timing.jsonl and claims/.

The r0 smoke is in results/smoke_r0/. Neither is used by finalize.

## Milestones
- [x] **Code written:** code/build_inputs.py, score62.py, finalize.py, known_answer.py, smoke_check.py, job.sh, smoke.sh, launch.sh, finalize.sh.
- [x] **Sanity test, prompts:** all 600 P1 prompts (6 tasks × 100) were rebuilt on gs15, and every input_sha256 equals E-0022's stored value (results/sanity/prompt_<task>.json). Cluster order and stored hashes are the same across all 42 E-0022 configs. The panel files are in /SSD/actquant_rloop/E-0062/ (sha256: json_kv df627112…, kilt_nq 1f9f4e6d…, kilt_triviaqa e604c8fb…, kilt_hotpotqa fdb151cb…, icl_banking77 63d1da3f…, icl_clinic150 6d347da3…).
- [x] **Sanity test, FP16 gold log-prob:** this cannot run as written (see Deviations 1). The substitute compares knap7 on gs15 with the stored A100 knap7 rows on 12 items:
  - scores equal on 12/12;
  - first-token top-1 equal on 12/12;
  - gold-minus-top-1 logit equal on 10/11;
  - generated text identical on 7/12. Four of the five differences are only the stop token: gs15 ends with "\n\n" where A100 ended with "\n".

  Details are in results/smoke_r0/smoke.md (r0).
- [x] **Smoke** (`E-0062-smoke-r2`: fp16 + knap7, 2 items × 6 tasks, J on 2+2 windows) passed with the production driver. It wrote per_unit.jsonl, metrics.json and outputs.jsonl.
  - `scripts/score.py --results results/smoke` gives verdict "none" with the single problem "no predictions block". That is expected: this is an engineering prereg with no win/kill rows.
  - The known-answer contrast passed.
  - Code hash now: a87b9c2b044c538225d3e3dd2f0d5782c465129ac359d4315b19645100a667e5. The smoke ran on rev 20da1bf3…; the only differences are smoke_check.py (analysis only) and a deleted `__pycache__`. The production files are byte-identical to the smoke's.
- [x] **Full run launched (r0):** `E-0062-full-g3-12090700` and `-g4-12090702`. The PI abandoned both (prereg r1).
- [x] **r1 fix round (exec_2):** score62.py now builds weights with w_method `awq_table`, and the r0 run_awq shim is removed. launch.sh now treats "abandoned" end lines as ended when it clears claims. The r0 raw rows were moved to raw/discarded_r0/.
- [x] **Smoke r1** (`E-0062-smoke-r1-12090728`, rc 0): fp16 + knap7, 2 items × 6 tasks, J on 2+2 windows.
  - fp16: 10/12 correct.
  - knap7: 9/12 correct. The knap7 rows match A100 on all 12: score, first-token top-1 and generated text all equal (r0 matched text on only 7/12).
  - Config build takes 0.6–1.8 s.
  - score.py: verdict "none", lock_ok true, and the only problem is "no predictions block" (expected for an engineering prereg).
  - The known-answer contrast was rerun and passes.
  - Code hash: d92835e5a5132c69cc9e66406c1c3d77cb826cb4fdfc151dd2c6f6bfc841aa70. It is identical to the smoke's rev.
  - Details: results/smoke/smoke.md.
- [x] **Full run r1 launched:** `E-0062-full-g3-12090729` and `E-0062-full-g4-12090729` with `bash code/launch.sh 3,4`.
- [x] **Done:** results/per_unit.jsonl is complete (76,200 rows) and the score.py output is saved as verdict.json. The write-up is in "Breakdown and outputs" (exec_3).

## Calls
- **2026-12-09 exec_1.** I rebuilt the 6-task P1 panel on gs15 (6 parallel CPU jobs, 600/600 hashes equal). I wrote the driver, finalize and launch code. The first smoke failed (tf5 fresh-AWQ crash); I fixed it with a shim inside score62.py and the second smoke passed. I launched the full run on GPU 3.
  - **Files changed (all inside experiments/E-0062):** report.md, jobs.jsonl, code/*, results/inputs/cfgs.json, results/sanity/*, results/smoke/*, results/logs/*, results/RAW_POINTER.md.
  - **Outside the project root:** /SSD/actquant_rloop/E-0062/ (panel files and raw/).
  - No project code (search_tf5) was edited.
- **2026-12-09 exec_2 (fix round, prereg r1).**
  - Code: switched score62.py to the AWQ table (`method w awq_table`, table save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16, as in E-0051 run51.py) and removed the fresh-AWQ tf5 shim. launch.sh now counts "abandoned" end lines when clearing claims.
  - Moved aside: the r0 raw rows to /SSD/actquant_rloop/E-0062/raw/discarded_r0/, and the r0 smoke to results/smoke_r0/.
  - Re-smoked: pass, with a build of about 1 s per config.
  - Relaunched on GPUs 3 and 4.
  - **Files changed:** code/score62.py, code/launch.sh, report.md, jobs.jsonl, results/smoke/* (new), results/smoke_r0/ (renamed from results/smoke), results/logs/E-0062-smoke-r1-12090728.log, results/logs/E-0062-full-g{3,4}-12090729.log.
  - **Outside the project root:** /SSD/actquant_rloop/E-0062/raw/ (discarded_r0/ plus the new rows). No search_tf5 edits.
- **2026-12-09 exec_3 (write-up, no new runs).** I wrote and ran code/analyze.py. It computes, per task × cap:
  - Spearman and Kendall of gs15 vs A100;
  - the accuracy spread;
  - the item-bootstrap SE of paired differences;
  - the rank correlation of J_gov, J_wiki, top-1 agreement and memory with accuracy;
  - the correlation of mean signals with accuracy;
  - J-misordered pairs, with their failure types and example items.

  I also filled in "Breakdown and outputs" and Cleanup, and set status: done.
  - **Files changed:** code/analyze.py (new), results/analysis.json (new), results/analysis.md (new), report.md.
  - Nothing outside experiments/E-0062.

## Breakdown and outputs
Full run (r1, AWQ table, gs15): 43 configs × 6 tasks × 100 items.

Sources:
- metrics.json (finalize): per config × task tables, failure types, J, throughput.
- results/analysis.json and results/analysis.md (code/analyze.py): the per-task tables below and all 21-config rankings.

Definitions used below:
- "Cap" means the 21 configs at one budget: 20 band draws plus the knapsack. "all" means the 42 non-FP16 configs.
- Every rank correlation uses gs15 accuracy over 100 items.
- Scores are oriented so that positive means "predicts higher accuracy": −J_gov, −J_wiki, top-1 agreement (gov), and memory bytes.
- Mean gold first-token log-prob and mean decision margin are outcome-side signals of the same run, not predictors.

### 1. gs15 vs A100 (E-0022), per task
Averaged over the 42 E-0022 configs, on the same items:

| task | score agreement | text agreement | mean abs. acc diff | mean (gs15 − A100) | FP16 | knap7 | knap13 |
|---|---|---|---|---|---|---|---|
| json_kv | 0.924 | 0.266 | 0.020 | −0.009 | 1.00 | 0.99 | 1.00 |
| kilt_nq | 0.980 | 0.829 | 0.012 | −0.002 | 0.56 | 0.37 | 0.46 |
| kilt_triviaqa | 0.981 | 0.882 | 0.010 | +0.001 | 0.88 | 0.83 | 0.86 |
| kilt_hotpotqa | 0.985 | 0.832 | 0.008 | −0.001 | 0.47 | 0.41 | 0.49 |
| icl_banking77 | 0.992 | 0.983 | 0.006 | +0.000 | 0.82 | 0.85 | 0.84 |
| icl_clinic150 | 0.987 | 0.975 | 0.009 | +0.002 | 0.96 | 0.88 | 0.96 |

On json_kv, text agreement is low (0.266) because the 100-token outputs diverge after the answer. Score agreement on json_kv is 0.924.

### 2. Per task × cap: spread, stack agreement, noise floor, and how each score ranks configs
Noise-floor columns:
- **Noise SE:** the item-bootstrap SE (2,000 resamples, paired by item) of the accuracy difference between two configs, as the median over all config pairs [min, max].
- **Sep.:** the share of config pairs whose |difference| is greater than 2 SE.

The last six columns are Spearman ρ with gs15 accuracy.

| task | cap | n | acc min–max (sd) | gs15 vs A100: Spearman / Kendall | noise SE, median [range] | sep. | −J_gov | −J_wiki | top1_gov | memory | mean gold_lp | mean dec. margin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| json_kv | all | 42 | 0.03–1.00 (0.280) | 0.99 / 0.93 | 0.054 [0.010, 0.072] | 0.78 | 0.79 | 0.77 | 0.77 | 0.74 | 0.77 | 0.73 |
| json_kv | 5.155 | 21 | 0.03–0.99 (0.238) | 0.98 / 0.94 | 0.055 [0.019, 0.070] | 0.67 | 0.39 | 0.47 | 0.34 | 0.43 | 0.64 | 0.68 |
| json_kv | 5.762 | 21 | 0.60–1.00 (0.114) | 0.95 / 0.84 | 0.051 [0.023, 0.069] | 0.61 | 0.32 | 0.32 | 0.29 | 0.17 | 0.50 | 0.43 |
| kilt_nq | all | 42 | 0.19–0.46 (0.061) | 0.96 / 0.87 | 0.042 [0.028, 0.054] | 0.33 | 0.61 | 0.61 | 0.58 | 0.66 | 0.29 | 0.51 |
| kilt_nq | 5.155 | 21 | 0.19–0.37 (0.046) | 0.96 / 0.91 | 0.040 [0.030, 0.051] | 0.20 | 0.16 | 0.10 | 0.12 | 0.44 | 0.28 | 0.63 |
| kilt_nq | 5.762 | 21 | 0.24–0.46 (0.052) | 0.92 / 0.80 | 0.041 [0.030, 0.053] | 0.26 | 0.14 | 0.16 | 0.06 | 0.23 | 0.46 | 0.34 |
| kilt_triviaqa | all | 42 | 0.51–0.86 (0.090) | 0.99 / 0.93 | 0.043 [0.020, 0.055] | 0.56 | 0.72 | 0.76 | 0.71 | 0.74 | 0.79 | 0.61 |
| kilt_triviaqa | 5.155 | 21 | 0.51–0.83 (0.062) | 0.96 / 0.91 | 0.044 [0.035, 0.054] | 0.27 | **−0.25** | −0.16 | −0.22 | 0.39 | 0.90 | 0.43 |
| kilt_triviaqa | 5.762 | 21 | 0.60–0.86 (0.059) | 0.96 / 0.86 | 0.035 [0.020, 0.053] | 0.37 | 0.57 | 0.71 | 0.48 | 0.29 | 0.62 | 0.55 |
| kilt_hotpotqa | all | 42 | 0.20–0.49 (0.058) | 0.99 / 0.93 | 0.041 [0.024, 0.051] | 0.32 | 0.61 | 0.60 | 0.59 | 0.71 | 0.55 | 0.64 |
| kilt_hotpotqa | 5.155 | 21 | 0.20–0.41 (0.048) | 0.94 / 0.86 | 0.041 [0.030, 0.051] | 0.20 | **−0.22** | −0.26 | −0.22 | 0.55 | 0.42 | 0.32 |
| kilt_hotpotqa | 5.762 | 21 | 0.24–0.49 (0.046) | 0.98 / 0.94 | 0.038 [0.025, 0.050] | 0.20 | 0.09 | 0.22 | 0.04 | 0.27 | 0.40 | 0.36 |
| icl_banking77 | all | 42 | 0.63–0.85 (0.054) | 0.99 / 0.95 | 0.040 [0.022, 0.057] | 0.30 | 0.61 | 0.55 | 0.63 | 0.66 | 0.72 | 0.49 |
| icl_banking77 | 5.155 | 21 | 0.63–0.85 (0.054) | 0.98 / 0.93 | 0.043 [0.030, 0.057] | 0.28 | 0.07 | −0.06 | 0.08 | 0.45 | 0.67 | 0.38 |
| icl_banking77 | 5.762 | 21 | 0.74–0.84 (0.029) | 0.96 / 0.91 | 0.033 [0.022, 0.043] | 0.10 | 0.15 | 0.25 | 0.25 | 0.24 | 0.39 | 0.09 |
| icl_clinic150 | all | 42 | 0.65–0.96 (0.071) | 0.99 / 0.93 | 0.039 [0.020, 0.060] | 0.43 | 0.74 | 0.67 | 0.75 | 0.77 | 0.89 | 0.66 |
| icl_clinic150 | 5.155 | 21 | 0.65–0.88 (0.059) | 0.96 / 0.88 | 0.044 [0.030, 0.058] | 0.30 | 0.24 | −0.11 | 0.27 | 0.33 | 0.85 | 0.31 |
| icl_clinic150 | 5.762 | 21 | 0.82–0.96 (0.033) | 0.96 / 0.91 | 0.032 [0.020, 0.042] | 0.15 | 0.08 | −0.02 | 0.11 | 0.23 | 0.65 | 0.44 |

Kendall τ of each score with gs15 accuracy (within cap; the "all" rows are in analysis.md):

| task | cap | −J_gov | −J_wiki | top1_gov | top1_wiki | memory |
|---|---|---|---|---|---|---|
| json_kv | 5.155 / 5.762 | 0.27 / 0.23 | 0.34 / 0.24 | 0.25 / 0.20 | 0.26 / 0.14 | 0.30 / 0.15 |
| kilt_nq | 5.155 / 5.762 | 0.09 / 0.10 | 0.10 / 0.12 | 0.05 / 0.04 | 0.05 / 0.10 | 0.34 / 0.15 |
| kilt_triviaqa | 5.155 / 5.762 | −0.21 / 0.46 | −0.10 / 0.55 | −0.18 / 0.39 | −0.03 / 0.42 | 0.28 / 0.23 |
| kilt_hotpotqa | 5.155 / 5.762 | −0.16 / 0.04 | −0.22 / 0.16 | −0.18 / 0.00 | −0.24 / 0.20 | 0.42 / 0.22 |
| icl_banking77 | 5.155 / 5.762 | 0.04 / 0.09 | −0.06 / 0.18 | 0.04 / 0.17 | −0.02 / 0.24 | 0.33 / 0.19 |
| icl_clinic150 | 5.155 / 5.762 | 0.22 / 0.05 | −0.06 / 0.02 | 0.23 / −0.07 | −0.01 / −0.12 | 0.23 / 0.16 |

What the two tables show:
- **Stack agreement on the ranking:** Kendall τ is 0.80–0.95 per task and cap, and Spearman ρ is 0.92–0.99. The lowest cell is kilt_nq at 5.762 (τ 0.80).
- **Pooled vs within-cap J:** pooled over both caps ("all"), ρ(−J_gov) is 0.61–0.79 per task. Within one cap it is between −0.25 and 0.39 in all 12 task × cap cells.
  - The cells at or below 0.16: kilt_nq (both caps), kilt_triviaqa 5.155, kilt_hotpotqa (both caps), icl_banking77 (both caps) and icl_clinic150 5.762.
  - The highest within-cap cells: kilt_triviaqa 5.762 (ρ 0.57) and json_kv 5.155 (ρ 0.39).
  - J_wiki and top-1 agreement behave the same way.
- **Memory bytes:** within cap, memory (the band draws vary below the cap) has a higher ρ than −J_gov in 10 of 12 cells. The exceptions are json_kv 5.762 and kilt_triviaqa 5.762.
- **Knapsack position:** within its cap, the knapsack (knap7 at 5.155, knap13 at 5.762) is first or tied first on all 6 tasks × 2 caps.
- **Noise floor:** the paired SE is 0.03–0.055 per task. Within cap, only 10–37% of config pairs are separable (> 2 SE) on the five non-json_kv tasks, and 61–67% on json_kv.
  - On icl_banking77 at 5.762 the accuracy sd across configs (0.029) is below the median paired SE (0.033).
  - On icl_clinic150 at 5.762, the sd (0.033) is about equal to the median SE (0.032).

### 3. Config ranking per task (gs15, all 42; the full rankings per cap are in analysis.md / analysis.json)
| task | top 5 | bottom 5 |
|---|---|---|
| json_kv | knap13 1.00, knap7 0.99, 5.762_12 0.94, 5.762_13 0.94, 5.762_15 0.94 | 5.155_04 0.23, 5.155_13 0.23, 5.155_07 0.20, 5.155_09 0.19, 5.155_18 0.03 |
| kilt_nq | knap13 0.46, 5.762_02 0.45, 5.762_13 0.45, 5.762_09 0.43, 5.762_03 0.41 | 5.155_03 0.25, 5.155_04 0.24, 5.762_04 0.24, 5.155_09 0.24, 5.155_15 0.19 |
| kilt_triviaqa | knap13 0.86, 5.762_09/13/15/16 0.84 | 5.155_02 0.61, 5.762_04 0.60, 5.155_16 0.59, 5.155_03 0.57, 5.155_15 0.51 |
| kilt_hotpotqa | knap13 0.49, knap7 0.41, 5.762_08 0.41, 5.762_06 0.39, 5.762_10 0.39 | 5.155_07 0.26, 5.762_04 0.24, 5.155_16 0.23, 5.155_02 0.21, 5.155_15 0.20 |
| icl_banking77 | knap7 0.85, knap13 0.84, 5.762_10 0.84, 5.762_07 0.83, 5.762_13 0.83 | 5.155_18 0.70, 5.155_19 0.70, 5.155_17 0.68, 5.155_01 0.66, 5.155_16 0.63 |
| icl_clinic150 | knap13 0.96, 5.762_02 0.93, 5.762_09 0.92, 5.762_12 0.92, 5.762_17 0.92 | 5.155_02 0.74, 5.155_15 0.74, 5.155_05 0.73, 5.155_07 0.66, 5.155_17 0.65 |

("5.762_12" means band_5.762_12.) Two band configs are in the bottom 5 on several tasks: band_5.155_15 on four tasks, and band_5.762_04, a 5.762 config that is in the overall bottom 5 on the three KILT tasks.

### 4. Failure types counted in the outputs (per task × cap, 2,100 items per cap; FP16 has 100 items)
| task | 5.155 | 5.762 | FP16 |
|---|---|---|---|
| json_kv | correct 844, hit_max_wrong 1256 | correct 1715, hit_max_wrong 385 | correct 100 |
| kilt_nq | correct 634, wrong 1160, hit_max_wrong 306 (placeholder 168) | correct 787, wrong 1008, hit_max_wrong 305 (placeholder 300) | 56 / 39 / 5 (1) |
| kilt_triviaqa | correct 1358, wrong 522, hit_max_wrong 220 (placeholder 222) | correct 1638, wrong 356, hit_max_wrong 106 (placeholder 211) | 88 / 11 / 1 (1) |
| kilt_hotpotqa | correct 609, wrong 1097, hit_max_wrong 394 (placeholder 237) | correct 756, wrong 1048, hit_max_wrong 296 (placeholder 219) | 47 / 50 / 3 (3) |
| icl_banking77 | correct 1552, label_wrong 544, empty 3, unparsable 1 | correct 1684, label_wrong 413, empty 3 | 82 / 18 |
| icl_clinic150 | correct 1641, label_wrong 455, empty 3, unparsable 1 | correct 1859, label_wrong 240, empty 1 | 96 / 4 |

How to read the table:
- **Placeholder** counts outputs that start with "[answer" or "[Answer" (template echo, a format failure). They appear in both "wrong" and "hit_max_wrong".
  - They are concentrated in a few configs. band_5.762_04 has 195 of its 300 KILT items, then band_5.155_15 113, band_5.762_17 86, band_5.762_08 85 and band_5.155_16 70.
  - 41 of 43 configs have at least one.
- **json_kv:** every json_kv failure is hit_max_wrong. The model writes a UUID that differs from the gold, and keeps writing until the 100-token limit. These are content failures: corrupted tails or a repeated prefix. The first token is mostly right (see the examples below).
- **ICL tasks:** failures are a wrong label number. The format is kept: generated tokens are 3.9 (banking77) and 4.2 (clinic150) for every config.

### 5. Where J fails: within-cap config pairs J_gov orders wrongly beyond the noise floor
I counted ordered pairs (A, B) in the same cap where J_gov(A) < J_gov(B), but B is more accurate than A by more than 2 paired-bootstrap SE. There are 420 ordered pairs per task.

Significant misorders per task:
- json_kv 88
- kilt_nq 40
- kilt_triviaqa 45
- kilt_hotpotqa 33
- icl_banking77 33
- icl_clinic150 29

The top 3 per task, with their examples, are in analysis.md. Representative pairs follow. gold_lp is the gold first-token log-prob and dm is the decision-token margin, both from the generating run.

- **json_kv (content failure):** A = band_5.155_04 (J_gov 0.0871, acc 0.23) vs B = band_5.155_05 (J_gov 0.0918, acc 0.86). Difference 0.63 ± 0.048.
  - Failures: A has 77 hit_max_wrong, B has 14. Both generate 100 tokens.
  - Gold `24de3bcc-f316-4d27-ba96-a6e1b6b37459`. A writes `24de3bcc-f316-4d27-ba96-24de3bcc-f316-4d27-ba96-…`, a repeated prefix (gold_lp −0.13, dm 2.62). B is exact (gold_lp −0.00, dm 9.75).
  - Gold `8e3112a9-…-f075ff8f435a`. A writes `…-f075ff85555a` (gold_lp −0.00, dm 10.62). The first token is right, and the error comes inside the UUID.
  - A second pair, band_5.155_18 (J_gov 0.0934, acc 0.03) vs band_5.155_17 (J_gov 0.0958, acc 0.52): A has 97 hit_max_wrong. Example: `24de3bcc-f53d-4d27-8c4f-2d0d2e2d2d2d … Wait, the user is asking…`.
- **kilt_nq / kilt_triviaqa (format failure):** A = band_5.762_04 (J_gov 0.0496) vs B = band_5.762_09 (J_gov 0.0531).
  - kilt_nq: acc 0.24 vs 0.43. hit_max_wrong 64 vs 9. Generated tokens 17.1 vs 7.0.
  - kilt_triviaqa: acc 0.60 vs 0.84. hit_max_wrong 32 vs 2. Generated tokens 11.4 vs 4.3.
  - Gold "Rebecca": A writes `[answer]\n\nAnswer: [answer]\n\nAnswer: [answer]…` (gold_lp −7.74). B writes `Rebecca` (gold_lp −1.22).
  - Gold "2,579": A writes `[answer]\nAnswer: The CN Tower has a total of 1,776 steps…`. B writes `2,579`.
  - Some A failures are content: `[Answer] Venice` for "London".
- **kilt_hotpotqa (format failure):** A = band_5.155_15 (J_gov 0.0864, acc 0.20) vs B = band_5.155_09 (J_gov 0.1076, acc 0.34). Difference 0.14 ± 0.041.
  - hit_max_wrong 43 vs 5. Generated tokens 11.9 vs 5.4.
  - Gold "Norwood, Massachusetts": A writes `[answer]\nAnswer: [answer]…` (gold_lp −10.84). B is correct (gold_lp −0.01, dm 5.50).
  - Gold "no": A writes `[Answer]\n\nAnswer: Yes, both … are American singers` (gold_lp −10.34). B writes `No`.
  - band_5.155_15 is also the A config of the largest kilt_nq misorder (vs band_5.155_19: 0.19 vs 0.37, hit_max_wrong 50 vs 7). Its kilt_triviaqa misorder is vs band_5.155_13 (0.51 vs 0.69).
- **icl_banking77 (content failure, format kept):** A = band_5.155_16 (J_gov 0.0814, acc 0.63) vs B = band_5.155_08 (J_gov 0.0985, acc 0.82). Difference 0.19 ± 0.043.
  - label_wrong 37 vs 18. Both generate 3.9 tokens.
  - Gold 12: A writes `74` (gold_lp −2.62, dm 0.62). B writes `12` (gold_lp −0.59, dm 1.38).
- **icl_clinic150 (content failure):** A = band_5.155_07 (J_gov 0.0940, acc 0.66) vs B = band_5.155_08 (J_gov 0.0985, acc 0.83).
  - label_wrong 34 vs 17.
  - Gold 150: A writes `30` (gold_lp −1.14). B writes `150` (gold_lp −0.02, dm 3.88).
  - Caveat on the signal: gold_lp scores only the first token. For gold 109, A wrote `10` with gold_lp −0.00 (dm 7.50), because the first token "1" is shared.

Summary of the failure kinds behind J's misorders:
- On json_kv and the ICL tasks, the lost items are content errors in a well-formed output: a wrong UUID span or a wrong label.
- On the three KILT tasks, the largest misorders involve configs with many "[answer]" placeholder or run-on outputs (format), together with content errors.

**Smoke only (2 items per task, not a result):**

| config | correct | per-task notes |
|---|---|---|
| fp16 | 10/12 | hotpotqa 1/2, banking77 1/2 |
| knap7 | 9/12 | the same 9 as A100's stored rows; generated text identical to A100 on 12/12 (r1) |

J values from the smoke:

| config | J_gov | J_wiki | top-1 agreement (gov) |
|---|---|---|---|
| fp16 | 1.63e-4 | 1.67e-4 | 0.987 |
| knap7 | 0.0462 | 0.0614 | 0.807 |

Example outputs from the smoke:
- **Loss, hotpotqa (knap7, same on both stacks):** output ' Istanbul\n\n' against gold 'Turkey'. The gold first-token log-prob is -13.29.
- **Win, clinic150 (knap7):** output ' 94\n\n', correct. The first-token top-1 logit is 35.25 on both stacks (r1). The decision margin is 3.62 on knap7 and 4.5 on fp16.
- **Loss, triviaqa item 1 (knap7):** output ' 🏆\n', scored 0 on both stacks. The gold first-token log-prob is -1.89 on knap7 and -0.33 on fp16, which answered correctly.

## Deviations from the prereg
1. **FP16 gold log-prob sanity.** The prereg asks for FP16 gold log-prob on 4 items within 0.1 nats of E-0022's stored value. That value does not exist: E-0022 has no FP16 arm and stores only top-20 raw logits, no log-probs. The substitute is the knap7 gs15-vs-A100 comparison above (score, top-1 id, gold-minus-top-1 logit, raw logit differences). Raw first-token logits differ by up to 1.75 on the common top-20 tokens (bf16). This does not change any comparison; it only replaces a check that cannot be run.
2. **Weights (r1).** The weights come from the AWQ table (w_method `awq_table`), as the r1 prereg asks. They are not built by E-0022's fresh `--w_method awq`, so the A100 side-by-side mixes the stack and the AWQ path. The r0 shim for fresh AWQ on tf5 (the pre_quant.py:184 crash) was removed. E-0060's fresh-AWQ runs on gs15 still need such a shim.
3. **Scorer reproduced inside score62.py.** Generation and scoring are copied line for line from e0013_score2.py; the unchanged file was not run as is. This was needed to add per-item resumable writes and the extra `Recorded` signals: gold first-token log-prob and margin, decision-token margin, content-step top-20.
   - The gold first token is the first non-whitespace token of tokenize(' ' + gold). It is scored only when the generated prefix before it equals the gold prefix; otherwise it is recorded as null with the reason. Step 0 is always recorded.
4. **Resident bytes.** These are measured as the parameter and buffer bytes of the built model. The weights are fake-quantized (bf16), so this is 16.38 GB for every config. The deployed size is `memory_bytes` (F.memory, the same accounting as E-0022's rows).
5. **J path.** J follows the E-0051 run51 phase_j path, fake mode only: FP16 reference = plain fp16 model, gov 16 × 8,192 and wiki 32 × 2,048 (E-0051's qwen3.pt), last 512 tokens via the KIVI cache. It is computed on the same awq_table model that generates.
6. **FP16 arm.** The FP16 arch is E-0053 axis_impact row 0 (all 16-bit; E-0060 uses the same one). In the table path, a linear at 16 bits stays FP16, so the build takes 1.8 s.

## Problems / what a fix round needs
- None blocking.
- **GPU-h:** about 13 GPU-h for the r1 run, plus about 1.2 GPU-h already spent by r0 (abandoned) and the smokes. The cap is 16 GPU-h.
- **json_kv cost:** json_kv items generate 100 tokens, and the per-item rate was measured on a 2-items-per-task mix.

## Cleanup
**Deleted:**
- /tmp/claude-0/s/194551123122/scratchpad/ka (known-answer scratch, under 1 MB);
- code/__pycache__ (left by known_answer.py, under 100 KB).

I also stopped a stray `find /` that I had started while looking for E-0022's panel (pids 145483 and 145478, killed by exact pid).

**Deleted (exec_2):** the scratch output of the known-answer rerun (/tmp/claude-0/s/566555769208/scratchpad/ka, under 1 MB) and code/__pycache__.

**Kept on purpose:**
- /SSD/actquant_rloop/E-0062/raw/discarded_r0/ (r0 rows, 2.3 MB): kept so the PI can compare fresh AWQ with the table on fp16 / knap7. It can be deleted after the PI reads this report.
- results/smoke_r0/: the r0 smoke, cited by the exec_1 audit trail.
- /SSD/actquant_rloop/E-0062/ (48 MB now): the panel files read by the running job, and raw/, where the full run writes;
- results/smoke/ (r1: raw 24 rows, smoke.md, smoke_check.json, score_out.txt): cited by the audit;
- results/sanity/ and results/logs/ (build, smoke and full logs).

**exec_3 (write-up):** I deleted nothing, because this call made no temporary files. analyze.py ran from the project folder and wrote only results/analysis.{json,md}. No processes are left; all five full jobs have rc 0 end lines.

**Still kept (needed by the audit and finalize):**
- /SSD/actquant_rloop/E-0062/ (99 MB total): raw/<cfg>.jsonl and J files (the input of finalize.sh), the 6 panel files, and raw/discarded_r0/ (2.3 MB).
  - discarded_r0/ can be deleted once the PI no longer wants the fresh-AWQ vs table comparison on fp16 / knap7.

**E-0060's 1.7 GB HF dataset cache** (/SSD/huggingface/datasets/json/default-*, written by E-0060's build job):
- E-0062 no longer reads it. finalize.sh and analyze.py read only raw/, E-0022's stored rows, and results/.
- score62.py did read the HELMET json through `datasets` (`hdata.load_data`) at job start, so a rerun of score62.py or build_inputs.py would read or rebuild such a cache. No E-0062 job is running.
- I did not delete it. E-0060 created it, and the folder also holds other default-* caches that were not created by E-0060's listed build. Whether to delete it is for E-0060 / the PI.
