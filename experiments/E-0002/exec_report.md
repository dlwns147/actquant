# E-0002 execution report (audit round 2): held-out class offsets on archived TREC coarse questions

## What changed in audit round 2
Round 2 changed no score, interval or metric. It fixed provenance and narrowed two claims.

1. **Runtime logs now reach the auditor.** The ten SLURM logs existed in `results/jobs/` all along. However, the audit bundler copies experiment directories with `shutil.ignore_patterns("*.log")` (rloop `loop.py`), so no `.log` file reached the auditor.
   - `code/e0002_fix2.py` copies every log byte for byte to `results/job_logs/<name>.log.txt`. The round-2 job's own log was copied by hand after it finished.
   - `results/analysis/job_logs_reconciliation.json` records each log's sha256 and checks its in-allocation `__RLOOP_T0`/`__RLOOP_T1` stamps against the seconds in `results/jobs.jsonl`. All nine completed jobs match to the second.
   - Job 1702952 was cancelled, so it has a start stamp and no end stamp.
2. **Operator record for the overwritten first FP16 allocation.** `results/operator_record/squeue_snapshots.txt` holds verbatim `squeue`/`scontrol` lines about E-0002 jobs. They were extracted with `code/extract_operator_record.py` from the executor session transcripts. Only snapshots taken while the jobs were live (before 05:00 KST) were kept. `SOURCES.txt` holds the transcripts' sha256 hashes.
   - The first allocation of job 1701208 ran on node n86. It started at 03:16:07 KST, derived from the time-left value. It was last seen RUNNING at 04:03:23 with 47:15 elapsed and was PENDING at 04:04:02.
   - That gives 0.7875–0.7986 GPU-hours, the same as round 1.
   - **This allocation is unverifiable at the level of runtime output.** There is no scheduler accounting record, because `sacct` is not permitted for this user. Its own log was overwritten by the requeue. The only surviving trace of its output is a partial log tail (progress lines up to question 101/175) and a 19,249-byte log listing, both captured at 03:40 KST.
3. **Input-identity claim narrowed** (`results/analysis/input_identity_scope.json`). The round-1 stdout statement "identical archived inputs throughout" is withdrawn. The evidence supports only this:
   - **Original map, all 175 questions, every arm:** the archived inputs are shown identical. The archived generator asserted at run time, for every question it recorded, that the identity-map token sequence hashes to the stored input sha256. The new scorer's stored `prompt_sha256` equals that same hash for 175/175 questions.
   - **Maps 1–3:** the archived generator stored no mapped-input hash. Identity is shown directly only for the questions whose archived label log-probabilities match the new ones exactly: 68 (FP16), 63 (`finals:7`, `finals:13`, `s0le:3`) or 65 (`s0le:6`) of 175.
   - **Remaining maps 1–3 questions:** identity is supported only by identical mapped gold labels (175/175) and identical source code. It is not shown.
   - The round-1 flag `item_rebuild_identical` compared only the forward-call helper `fwd()` and the row-selection expression, not rebuilt token sequences. It is renamed `fwd_helper_and_row_selection_identical`.
4. **Ceiling contrasts reported with both endpoints** (`results/analysis/offset_ceiling_endpoints.json`):
   - Where an optimum is bracketed, "raw minus FP16 ceiling" is given as [raw − FP16 upper, raw − FP16 lower].
   - "Ceiling minus ceiling" subtracts opposing endpoints.
   - The scalars in `offset_ceiling.json` are superseded.
5. **Generated tokens unavailable.** The archived generator kept only the parsed class and the generated-token count (record keys: gold, k, lp, n_tok, ok, pred), not the generated text or tokens.
   - The discordance tables list parsed predictions only.
   - The 95% gate is a **parsed-class agreement** gate.
   - The failed gates are unchanged: the 5.155 GiB knapsack (`finals:7`) scores 0.926, 0.909 and 0.937 on maps 0–2.

## Summary
The question is whether one fixed six-class preference vector, estimated per budget and label map, explains the gain of the unchanged knapsack allocation over the uncompressed reference on held-out archived TREC coarse questions. All six-label scores were recovered for 175 unique questions, five arms and four label maps. The known-answer fixtures passed, every prompt aligned, and the archived generated accuracies were reproduced.

The round-0 report overstated the margin result, and this report corrects it. These are the primary 90% intervals (seed-17 split) in the eight knapsack cells:
- **Held-out residual accuracy:** six intervals lie above +0.02. The other two cross +0.02: 5.762 GiB on maps 1 and 3.
- **Mean AUROC change** (AUROC = area under the receiver operating characteristic curve): every interval lies above 0 and every interval crosses +0.02.
- **Question-dependent shift fraction κ:** every lower bound lies above 0.10.

Two further corrections:
- **Compute.** A scheduler requeue went unrecorded, so actual compute was about 3.57 GPU-hours. That is above the 3 GPU-hour cap, not the 2.78 GPU-hours reported in round 0.
- **New ceiling.** The gold-informed accuracy ceiling for an optimally chosen constant offset is now reported.

Interpretation is left to S8.

## What changed in this round (audit round 0 blocking issues)
1. **Summaries corrected from the saved intervals.** Every number below is copied from `results/analysis/cells.json`. A classification against the margins for every seed and cell is in `results/analysis/margin_classification.json`. The round-0 claims were wrong in three places:
   - "every interval above +0.02" was false for ordering and for two residual-accuracy cells;
   - "seeds 29/43 do not include values at or below +0.02" was false;
   - "every ΔAUROC interval inside ±0.02 for the 5.762 GiB `s0le` arm" remains true (see Results).
2. **Job provenance.**
   - All runtime logs are present in `results/jobs/` (round-2 note: the bundler excludes `*.log`, so they are mirrored as `results/job_logs/*.log.txt`).
   - `results/analysis/job_accounting.json` gives a disposition for every submission script, using the squeue snapshots recorded at the time.
   - It records a previously undetected requeue of the FP16 scoring job.
   - It gives the writer job of every final score file.
   - `results/analysis/provenance.json` holds hashes, line counts and the `s0le` split check.
3. **Decoder check verified against the archived records.**
   - The archived greedy records are now in `results/archived_inputs/`.
   - The archived generator script is in `code/project_copy/rename_probe_R17_archived_generator.py`.
   - `results/analysis/decoder_verification.json` checks that the mapped inputs and scoring convention match.
4. **Optimal constant-offset ceiling.** `results/analysis/offset_ceiling.json` reports, per arm and map:
   - the gold-informed optimum on all 175 questions, solved as a mixed-integer program and certified by re-evaluation;
   - a held-out cross-fit variant, labelled separately.

Non-blocking items addressed:
- √κ intervals and threshold classification;
- valid bootstrap draw counts;
- the renaming rule;
- the scope of the noise measurement;
- the 70.5% labelling;
- dtype and eval mode;
- a scoped change listing.

## What was run
- **Model and data:**
  - Model: Qwen3-8B.
  - Prompts: the archived HELMET 16K TREC coarse prompts, 200 verdict rows covering 175 unique prompt hashes.
  - Label maps: the original map plus the three R17 renamings (described under Deviations).
- **Arms:**
  - the unquantized reference, called "FP16" in the prereg. It actually runs in **bfloat16**, because the evaluator is constructed with `dtype=process_dtype('bfloat16')`;
  - knapsack `finals:7` (5.155 GiB) and `finals:13` (5.762 GiB);
  - descriptive arms `s0le:3` (5.155 GiB) and `s0le:6` (5.762 GiB).
- **Scoring:**
  - For each unique prompt and map, each of the six class names is scored as log P(" c") + log P(newline stop): one prefill followed by teacher forcing, on an L40S GPU, under `torch.no_grad()`.
  - The model is in eval mode: `LlamaEvaluator` calls `model.eval()` at construction and in `sample()`. This was checked by code inspection; no runtime flag was logged.
  - Architectures are read from the archived `archs.csv` rows: `axis_impact` fp16, `finals` idx 7 and 13, `s0le` idx 3 and 6.
- **Analysis:**
  - Prereg Metrics 1–5 are computed by `e0002_analyze.py`.
  - This round's supplement is `code/e0002_fix1.py`. It is CPU only and makes no model calls. It works from the saved scores, the saved bootstrap counts and the archived records.

## Commands
Run from the repository root.
- `JOB` stands for `.venv/bin/python -m rloop --root <repo> job --exp E-0002`.
- `CJ` stands for `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh`, which runs inside docker image `actquant:260518`.
- `PIP` stands for `pip install -q --no-deps` of the `huggingface_hub-0.30.2` and `transformers-4.51.3` wheels.
```
JOB -- CJ 'PIP && python3 -u tests/rloop/e0002_score.py --rows finals:13 --limit 1 --out save/rloop_e0002/smoke_finals13.jsonl'   # smoke
JOB -- CJ 'PIP && python3 -u tests/rloop/e0002_score.py --rows fp16 --out save/rloop_e0002/fp16.jsonl'
JOB -- CJ 'PIP && python3 -u tests/rloop/e0002_score.py --rows finals:7 --out save/rloop_e0002/finals_7.jsonl'
JOB -- CJ 'PIP && python3 -u tests/rloop/e0002_score.py --rows finals:13 --out save/rloop_e0002/finals_13.jsonl'
JOB -- CJ 'PIP && python3 -u tests/rloop/e0002_score.py --rows s0le:3,s0le:6 --out save/rloop_e0002/s0le_36.jsonl'
python3 -c "split s0le_36.jsonl by r['tag'] into s0le_3.jsonl / s0le_6.jsonl"            # verified in provenance.json
JOB -- CJ 'python3 -u tests/rloop/e0002_analyze.py <repo>/experiments/E-0002/results/analysis'
JOB --gpus 0 --slurm=--partition=cpu-max10,cpu-max16,cpu-max24 --slurm=--qos=nogpu -- CJ 'python3 -u <repo>/experiments/E-0002/code/e0002_fix1.py <repo>/experiments/E-0002'
python3 experiments/E-0002/code/make_figures.py experiments/E-0002/results
python3 experiments/E-0002/code/extract_operator_record.py experiments/E-0002/results/operator_record/squeue_snapshots.txt   # round 2, login node (reads session transcripts)
JOB --gpus 0 --slurm=--partition=cpu-max10,cpu-max16,cpu-max24 --slurm=--qos=nogpu -- CJ 'python3 -u <repo>/experiments/E-0002/code/e0002_fix2.py <repo>/experiments/E-0002'   # round 2, job 1703071, 72 s, 0 GPUs
```

## Sanity and known-answer checks
| Check | Result |
|---|---|
| Planted class vector: pairwise differences recovered; held-out residual accuracy 0, κ 0, AUROC change 0 | passed (max error 2.4e-15) |
| Doubling fixture: winners and ranks preserved, κ above 0.10 | passed (κ = 1.0, zero rank transitions) |
| Binary reversal: AUROC goes from 1 to 0 | passed |
| Prompt and gold alignment, five arms × four maps | 175/175 questions in every arm, 0 misaligned |
| Identity-map prompt hash vs. the stored `s0le` run | 200/200 match |
| Repeat noise: 24 hash-selected prompts covering all six classes, **original map only** | max absolute score difference 0.0 in every arm. Scoring of these inputs is deterministic. The noise tolerance used for maps 1–3 is an extrapolation from the original map. |
| Archived generated accuracy, R17 L40S records, 175 unique questions, original map | FP16 0.680 (target 0.680); `finals:7` 0.789 and `finals:13` 0.789 (target 0.789); `s0le:6` 0.680 (target 0.680) |
| Bootstrap re-run from the saved counts (`cells_supplement.json`) | reproduces every interval in `cells.json` to within 2e-16 |

**Correction.** Round 0 attributed 70.5% FP16 accuracy to an "A100 200-row archive". That number is actually the row-weighted accuracy of the R17 **L40S** generations; no A100 FP16 verdict file exists. The R17 L40S row-weighted accuracies are:

| FP16 | `finals:7` | `finals:13` | `s0le:3` | `s0le:6` |
|---|---|---|---|---|
| 0.705 | 0.815 | 0.800 | 0.760 | 0.705 |

The archived **A100** 200-row verdict accuracies exist only for the compressed arms:

| `finals:7` | `finals:13` | `s0le:3` | `s0le:6` |
|---|---|---|---|
| 0.815 | 0.800 | 0.765 | 0.715 |

## Results: seed-17 primary split, knapsack cells
Setup for this table:
- Intervals are 90% paired bootstrap intervals: 10,000 question-cluster draws over n = 175 questions, shared across cells.
- Every one of the 10,000 draws gave a defined AUROC in every cell; no draw was discarded.
- Residual accuracy is in fractions (0.01 = 1 percentage point). ΔAUROC is in AUROC units.

C-0024 (constant class preferences explain the gain) predicts three things:
- residual accuracy within ±0.02;
- ΔAUROC within ±0.02;
- the upper bound of κ at most 0.10.

The κ column also shows its square root.

| Cell | Residual acc. [90% CI] | vs ±0.02 | Mean ΔAUROC [90% CI] | vs ±0.02 | κ [90% CI] | √κ [90% CI] |
|---|---|---|---|---|---|---|
| 5.155 / map0 | 0.120 [0.063, 0.154] | above | 0.021 [0.011, 0.033] | crosses | 0.927 [0.902, 0.974] | 0.963 [0.950, 0.987] |
| 5.155 / map1 | 0.063 [0.023, 0.114] | above | 0.020 [0.010, 0.031] | crosses | 0.889 [0.861, 0.936] | 0.943 [0.928, 0.967] |
| 5.155 / map2 | 0.080 [0.034, 0.131] | above | 0.025 [0.014, 0.038] | crosses | 0.948 [0.923, 0.994] | 0.973 [0.961, 0.997] |
| 5.155 / map3 | 0.074 [0.034, 0.120] | above | 0.026 [0.016, 0.038] | crosses | 0.903 [0.870, 0.959] | 0.950 [0.933, 0.980] |
| 5.762 / map0 | 0.097 [0.063, 0.143] | above | 0.021 [0.013, 0.031] | crosses | 0.977 [0.950, 1.032] | 0.988 [0.974, 1.016] |
| 5.762 / map1 | 0.046 [0.006, 0.086] | **crosses** | 0.018 [0.009, 0.028] | crosses | 1.003 [0.979, 1.055] | 1.001 [0.990, 1.027] |
| 5.762 / map2 | 0.069 [0.034, 0.103] | above | 0.019 [0.011, 0.028] | crosses | 1.000 [0.970, 1.061] | 1.000 [0.985, 1.030] |
| 5.762 / map3 | 0.057 [0.017, 0.103] | **crosses** | 0.023 [0.014, 0.034] | crosses | 0.994 [0.957, 1.062] | 0.997 [0.978, 1.030] |

How to read the classification columns:
- "above" means the lower bound exceeds +0.02.
- "crosses" means the interval contains +0.02. Every ΔAUROC lower bound is between 0.009 and 0.016, so every ΔAUROC interval is above 0 but contains +0.02. No ΔAUROC interval lies within ±0.02.
- Every κ and √κ lower bound exceeds 0.10. The two scales give the same threshold classification in every cell, seed and arm.

Generated and constrained gains per cell (knapsack minus FP16 accuracy over the unique questions):

| | map0 | map1 | map2 | map3 |
|---|---|---|---|---|
| 5.155 GiB, generated | 0.109 | 0.086 | 0.063 | 0.051 |
| 5.155 GiB, constrained | 0.103 | 0.057 | 0.074 | 0.063 |
| 5.762 GiB, generated | 0.109 | 0.074 | 0.069 | 0.063 |
| 5.762 GiB, constrained | 0.114 | 0.040 | 0.063 | 0.063 |

**Analysis seeds 29 and 43.** These seeds change only the fold split; they reuse the same single model per arm and are not independent runs. Residual-accuracy results by seed:

| Seed | Lower bound above +0.02 | Intervals crossing +0.02 |
|---|---|---|
| 29 | 7 of 8 knapsack intervals | 5.762 / map1 [0.006, 0.086] |
| 43 | 6 of 8 | 5.762 / map1 [0.006, 0.086] and 5.762 / map3 [0.017, 0.097] |

ΔAUROC does not depend on the split, so it is identical across seeds. The κ lower bounds for seeds 29 and 43 range from 0.869 to 0.975.

**Descriptive `s0le` arms (seed 17):**

| Arm | Residual accuracy | Mean ΔAUROC | κ |
|---|---|---|---|
| `s0le:3`, 5.155 GiB | 0.051–0.086. Above +0.02 on maps 0 and 3; crosses on maps 1 and 2 (map 2: [0.000, 0.091]). | 0.020–0.026. Every interval above 0 and crossing +0.02. | 0.90–0.98 |
| `s0le:6`, 5.762 GiB | −0.029 to 0.006. Every interval crosses ±0.02, for example map 3 [−0.057, 0.011]. | 0.000–0.005. Every interval within ±0.02. | 0.90–0.98 |

**Rank transitions and offsets.** Per-cell fitted offsets and rank-transition counts are in `results/analysis/details.json`. In the original map at 5.762 GiB:
- 11,990 positive–negative pairs stay correctly ordered;
- 37 go from correct to reversed;
- 326 go from reversed to correct.

## Gold-label ceiling for an optimally chosen constant class offset (new in this round)
**Definition.** b is a vector of six class offsets, with b_0 = 0. The ceiling is the largest constrained accuracy, argmax_c(score_c + b_c) with lowest-index tie break, that any b attains on the **same** 175 questions, using their gold labels. It is therefore an optimistic in-sample reference, not a held-out quantity.

**Method.** The optimum was solved as a mixed-integer program (HiGHS, zero optimality gap) in two directions:
- **Lower bound.** Each question's gold label must win by a margin of at least 10⁻³ or 10⁻². The returned offsets are then re-evaluated with the exact argmax; that re-evaluation is the certified lower bound.
- **Upper bound.** The relaxation counts as wins any gold label within 10⁻³ of the maximum. This makes it robust to solver tolerance.
- The search box |b_c| ≤ 5 × (largest within-question score spread) + 1 does not bind. Any gap between sorted offsets larger than the spread can be shrunk to the spread without changing any comparison.

Where the two bounds differ, the table shows them as [lower, upper]. The difference is always 1–3 questions out of 175.

| Label map | FP16 raw constrained accuracy | FP16 optimal-offset ceiling | `finals:7` raw | `finals:13` raw |
|---|---|---|---|---|
| map0 | 0.680 | [0.731, 0.737] (128–129 of 175) | 0.783 | 0.794 |
| map1 | 0.720 | 0.743 exact (130) | 0.777 | 0.760 |
| map2 | 0.709 | 0.749 exact (131) | 0.783 | 0.771 |
| map3 | 0.714 | [0.743, 0.749] (130–131) | 0.777 | 0.777 |

The knapsack's raw constrained accuracy minus the FP16 ceiling is an in-sample point estimate. No interval was computed, because the ceiling would have to be re-optimized in every bootstrap draw. Where the FP16 optimum is bracketed, both endpoints are shown, in questions out of 175 and in accuracy (from `offset_ceiling_endpoints.json`):

| Budget | map0 | map1 | map2 | map3 |
|---|---|---|---|---|
| 5.155 GiB | 8–9 (0.046–0.051) | 6 (0.034) | 6 (0.034) | 5–6 (0.029–0.034) |
| 5.762 GiB | 10–11 (0.057–0.063) | 3 (0.017) | 4 (0.023) | 5–6 (0.029–0.034) |

Like-for-like, with both arms given their own optimal offsets, the knapsack ceiling minus the FP16 ceiling is shown below. Opposing bracket endpoints are subtracted, so the range is [knapsack lower − FP16 upper, knapsack upper − FP16 lower]:

| Budget | map0 | map1 | map2 | map3 |
|---|---|---|---|---|
| 5.155 GiB | 0.080–0.091 | 0.091–0.097 | 0.086–0.091 | 0.074–0.086 |
| 5.762 GiB | 0.097–0.103 | 0.086 | 0.069–0.074 | 0.074–0.080 |

Across maps, that gives 0.074–0.097 at 5.155 GiB and 0.069–0.103 at 5.762 GiB. Round 1 reported 0.080–0.091 at 5.155 GiB using lower bounds only.

For the `s0le` arms, raw accuracy minus the FP16 ceiling (both endpoints) is:
- −0.023 to +0.040 for `s0le:3`;
- −0.080 to −0.017 for `s0le:6`. Round 1 reported −0.074 at the low end, because it used only one endpoint.

All ceilings for every arm and map are in `results/analysis/offset_ceiling.json`.

**Held-out cross-fit variant (separate).** Gold-optimal offsets fitted on one seed-17 fold and applied to the other give FP16 accuracy 0.63–0.70, below FP16's raw 0.68–0.72. This number is unstable: the gold-optimal offsets are not unique, and two solver runs of the same program (login node vs. compute node) returned different optima, moving the cross-fit accuracy by up to 0.03. It is recorded only to show that the in-sample ceiling does not carry over to held-out questions.

## Decoder verification (generated vs. constrained answers)
**Code identity.** The archived R17 generator (`tests/rename_probe.py`, copied to `code/project_copy/`) and the new scorer (`tests/rloop/e0002_score.py`) use identical code to:
- rebuild the 200 HELMET items;
- build the label list;
- construct the maps (`maps_for`);
- substitute labels;
- tokenize;
- score candidates (`cand_lp`).

**Direct input check.** For questions where the archived run scored candidate labels, its terminated log-probabilities can be compared with the new ones. The archived run scored candidates whenever this arm, or a stored budget arm, erred under the original map. Coverage was:
- 68 questions per map for FP16;
- 63 per map for the knapsack arms and `s0le:3`;
- 65 per map for `s0le:6`.

In total, 142–224 label scores were compared per arm and map. The **maximum absolute difference is 0.0** in all 20 arm–map cells. Identical teacher-forced log-probabilities imply identical mapped inputs and the same scoring convention, **for those questions only**.

**Scope of the identity claim (round 2).** Identity of archived and new inputs is shown for:
- all 175 questions on the original map, in every arm, via the shared input sha256;
- on maps 1–3, only the 63–68 log-probability-matched questions per arm and map.

For the other questions on maps 1–3, no historical mapped-input hash exists. Identity there is supported only by identical mapped gold labels and identical source code; it is not shown. Per-cell counts are in `results/analysis/input_identity_scope.json`. The code-identity flag formerly named `item_rebuild_identical` compares the `fwd()` helper and the row-selection line, not token sequences.

**Other checks.** In every cell:
- the archived mapped gold equals the new mapped gold (0 mismatches);
- every archived prediction is one of the six class names;
- every archived correctness flag equals "prediction == mapped gold".

**Conventions.**

| Answer type | Rule |
|---|---|
| Generated | Greedy decoding (`do_sample=False`, `num_beams=1`), stopping at end-of-sequence or any newline token, at most HELMET's `generation_max_length` tokens. The prediction is HELMET's `parsed_output`; correctness is exact match against the mapped gold. The archive kept only this parsed class and the token count, so **generated token sequences are unavailable** and the discordance tables list parsed predictions. |
| Constrained | Argmax over the six terminated label scores, with ties broken toward the lowest class index. |

**Parsed-class agreement between generated and constrained answers**, all 175 questions:

| Arm | map0 | map1 | map2 | map3 |
|---|---|---|---|---|
| FP16 | 0.989 | 0.989 | 0.994 | 1.000 |
| `finals:7` (5.155 GiB) | **0.926** | **0.909** | **0.937** | 0.954 |
| `finals:13` (5.762 GiB) | 0.989 | 0.960 | 0.994 | 0.966 |
| `s0le:3` | 0.943 | 0.931 | 0.931 | 0.971 |
| `s0le:6` | 0.954 | 0.943 | 0.949 | 0.971 |

The 5.155 GiB knapsack fails the registered 95% gate on maps 0–2. Generated-answer attribution is therefore not supported in those cells, and only the score-based results apply there.

Agreement on the log-probability-verified subset is lower, for example 0.78–0.91 for `finals:7`. That subset is selected for questions where some arm erred, so it is not a random sample.

## Compute accounting (corrected)
| Item | GPU-hours |
|---|---|
| Recorded in `results/jobs.jsonl` (eight original jobs; the two audit-round CPU jobs are recorded with 0 GPUs) | 2.778 |
| **Unrecorded first allocation of job 1701208 (FP16 scoring)**: reconstructed from the operator record only; runtime output unverifiable | 0.788–0.799 |
| **Corrected total** | **3.566–3.577** |
| Worst case, if both unobserved queue windows below were also used | 3.923 |
| Registered cap | 3.0 |
| Round-2 supplement (job 1703071, CPU partition, 0 GPUs, 72 s) | 0.0 |

Evidence for each term:
- Every recorded term is backed by a log whose in-allocation stamps reproduce the recorded seconds (`job_logs_reconciliation.json`; logs in `results/job_logs/`).
- The first-allocation term rests on verbatim `squeue` snapshots in `results/operator_record/squeue_snapshots.txt`, not on scheduler accounting.

**Details of the unrecorded allocation.**
- Job 1701208 first ran on node n86 from 03:16:07.
- It was requeued by the scheduler between 04:03:23 (RUNNING, elapsed 47:15) and 04:04:02 (PENDING, elapsed 0:00).
- It reran on n83 from 04:06:15 to 04:37:15.
- The requeue truncated the SLURM log, and rloop measures time from in-allocation stamps because `sacct` is not permitted for this user. Only the second run was recorded.
- `fp16.jsonl` was written entirely by the second run: the scorer writes with mode `'w'`, and the file has 175 lines.

**Undetected-requeue windows.** Queue snapshots leave unobserved windows in which an undetected allocation could have occurred. There is no evidence one did. The windows bound any such time to at most:
- 0.09 h for job 1701429;
- 0.26 h for job 1701433.

**Submission scripts without a job record:**
- `031520_0ee33b`, a duplicate `finals:13` submission, **never ran**:
  - no SLURM output file exists, and SLURM creates it when a job starts;
  - it was absent from the queue at 03:40:28 and 03:50:57, while its two sibling submissions were listed;
  - there is no wrapper row, although the wrapper writes one whenever sbatch returns;
  - the launching session ended at 03:15:14, and the script is stamped 03:15:20.
- `034051_6bca8c`, a fixtures-only job with no GPU, was pending as job 1701434 and was **cancelled before it started** (04:00:56).

**Writer of each final score file:**

| File | Job | Notes |
|---|---|---|
| `fp16.jsonl` | 1701208 | second run |
| `finals_7.jsonl` | 1701209 | |
| `finals_13.jsonl` | 1701429 (`034041_a2bda7`) | |
| `s0le_36.jsonl` | 1701433 | `s0le_3.jsonl` and `s0le_6.jsonl` are its records filtered by tag, verified record by record in order |

The copies in `results/raw_scores/` are byte-identical to the originals (sha256 in `provenance.json`).

## Deviations from the prereg
1. **The GPU-hour cap was exceeded.** Actual use was about 3.57 GPU-hours against the 3 GPU-hour cap, because of the unrecorded scheduler requeue described above. The overrun was not visible at run time: the job command measured only the second allocation, and scheduler accounting is not available on this cluster.
2. **Renamed maps are question-dependent.** In the R17 renamings, maps 1–3 are not single fixed permutations shared across questions:
   - For TREC coarse (labels 0–5), map k rotates the six labels cyclically by 1 + ((k − 1) + i) mod 5 positions, where i is the question's row index.
   - The permutation behind a given label string therefore differs between questions within the same map.
   - Offsets fitted in maps 1–3 are preferences over label **strings** averaged over these varying permutations.
   - If the intended estimand needs one permutation fixed across all questions, that contrast was not measured.
3. **Repeat noise was measured on the original map only** (24 prompts). The noise tolerance used for maps 1–3 is an extrapolation.
4. **No timed preflight before full scoring.** The registered preflight called for a fixture run and a timed one-item extrapolation before full scoring. A successful one-item smoke job ran: 11 s per question with four maps, logged in the launching session. However, no fixture run was recorded before full scoring. The fixtures were validated with the later analysis.
5. **Code location.** The scoring and analysis code lives in new files under project `search/tests/rloop/`, because it imports the project evaluator. Copies are in `code/project_copy/`. The supplement for this round, `code/e0002_fix1.py`, is inside the experiment directory.
6. **CPU analysis charged as GPU.** The round-0 CPU-only analysis ran in a 1-GPU L40S slot and was charged 0.106 GPU-hours. This round's supplement ran on a CPU partition with 0 GPUs. One submission of it (job 1702952) was cancelled after 74 s to fix the robustness of the ceiling's upper bound; its outputs were overwritten by the completed run.
7. **No `predictions` block.** The prereg has no machine-readable `predictions` block. `results/metrics.json` therefore holds residual accuracy, κ, mean ΔAUROC and the gains per cell, with one value per analysis seed.

## Changed files outside the experiment directory
All in the project repository. `search/tests/` is git-ignored, so the listing comes from file timestamps in the execution window (2026-12-03 01:59–06:00 KST).

| Path | Change |
|---|---|
| `search/tests/rloop/e0002_score.py` | new, 02:59 |
| `search/tests/rloop/e0002_analyze.py` | new, 02:51 |
| `search/save/rloop_e0002/` | score outputs: `smoke_finals13`, `fp16`, `finals_7`, `finals_13`, `s0le_36`, `s0le_3`, `s0le_6` `.jsonl` |

Other files modified in the same window belong to other experiments running in parallel: the `e0003`–`e0014` scripts and `search/PROJECT.md`. None of them references E-0002's outputs, except that `e0014_exclusive_wins.py` mentions `save/rloop_e0002/fp16.jsonl` in a message saying the file was not yet available. No existing tracked project file was modified by E-0002.

## Files
- `results/raw_scores/*.jsonl`: per-question six-label scores, prompt hashes and repeats.
- `results/archived_inputs/`:
  - R17 greedy-generation records for the five arms, TREC coarse only;
  - the four A100 verdict files used for row weights and archived accuracy.
- `results/analysis/`:
  - from round 0: fixtures, alignment and reproduction, repeat noise, decoder agreement with discordant rows, cells with intervals for all seeds, details, decision inputs, bootstrap counts, and the per-question scores for the sibling ordering thread T02 (`scores_for_T02.json`);
  - new in this round: `margin_classification.json`, `cells_supplement.json`, `decoder_verification.json`, `offset_ceiling.json`, `provenance.json`, `job_accounting.json`.
- `results/jobs/`: SLURM logs and submission scripts.
- `results/job_logs/*.log.txt`: byte-identical copies of the SLURM logs. The audit bundler drops `*.log`.
- `results/operator_record/`:
  - `squeue_snapshots.txt`: verbatim scheduler observations;
  - `SOURCES.txt`: the hashes of the source transcripts.
- Round 2 in `results/analysis/`: `job_logs_reconciliation.json`, `input_identity_scope.json`, `offset_ceiling_endpoints.json`.
- `results/jobs.jsonl`: the job-command records.
- `results/metrics.json` and `results/figures/`, listed in `results/figures.yaml`.
