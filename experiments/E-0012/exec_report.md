# E-0012 execution report — answer agreement under answer-preserving shuffles (C-0042)

**Summary.** C-0042 claims that a compressed configuration's benchmark ranking follows how often its own answers stay the same when demonstrations or documents are reordered without changing the correct answer. We decoded 201 synthetic, benchmark-free prompts in four orders each with the knapsack and `s0le` configurations of Qwen3-8B at 4.548, 5.155, 5.357 and 5.762 GiB. The registered metric is the number of budgets where the agreement sign matches the archived benchmark point-estimate winner, with a prediction of 4 (above 3). It came out at **1 of 4**. The sign was opposite at 4.548, 5.155 and 5.357 GiB, and at 5.762 GiB it matched only by +0.003 with a 95 % interval spanning zero. No arm exceeded 0.98 agreement. All three known-answer checks passed. Interpretation is left to S8.

## Question
Is reference-free shuffle agreement higher for the knapsack at 5.155 and 5.762 GiB and higher for `s0le` at 4.548 and 5.357 GiB?

## What was run
- **Model and arms.** Qwen3-8B with each arm's weight, KV-cache and pruning configuration (8 arms):
  - knapsack (`save/awq_table/2611101700_Qwen3-8B_..._finals/archs.csv`, idx 1, 7, 9, 13);
  - `s0le` (`save/awq_table/2611231600_Qwen3-8B_..._s0le/archs.csv`, idx 0, 3, 4, 6).
  - The budget in each row was asserted at load time.
- **Prompts** (`code/e0012_shuffle.py`; manifest in `results/manifest.json`). There are 201 base prompts, 67 from each of the three generator seeds 0, 1 and 2, with the two families alternating. No benchmark data and no 16-bit (FP16) outputs were used.
  - *cls* (102 prompts, about 550 tokens): in-context classification. Eight disjoint semantic categories are each mapped to a random single-letter label, with 8 demonstrations per category (64 in total). The query is a held-out member of one category.
  - *kv* (99 prompts, about 4.2K tokens): record lookup. 240 records of the form "Record NNNN: the code word is W.", and the question asks for one of them.
- **Orders.** Each prompt has four orders: o0 is the generator's order, o1 is its reverse, and o2 and o3 are seeded random permutations. o0 is also decoded a second time to check repeatability.
- **Answer.** The answer is the argmax next token, which is greedy and deterministic. It goes through the real cache path: the prompt minus its last token is prefilled, and the last token then attends to the arm's quantized and pruned cache.
  - Answers were restricted to words and letters that are a single token after a space in the Qwen3 tokenizer. This left 23 letters and the filtered word list stored in the manifest.
- **Metrics** (`code/e0012_analyze.py`):
  - *Agreement*: per prompt, the fraction of the 6 order pairs with identical answers.
  - *Accuracy*: per prompt, the fraction of the 4 orders answered correctly.
  - Both are averaged over prompts. Paired 95 % intervals come from 10,000 bootstrap resamples over base prompts.
  - *Stable-wrong*: a prompt where all four orders give the same wrong answer.
  - *Pilot*: the first 32 interleaved base prompts with orders o0 and o1 only, reported as a subset of the same data.

## Commands (from the repository root; scripts run inside the search directory in the docker image)
```
python -m rloop --root <rloop> job --exp E-0012 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps <hf_hub wheel> <transformers-4.51.3 wheel> && python3 -u tests/rloop/e0012_shuffle.py --manifest_only --out <results>/manifest.json && python3 -u tests/rloop/e0012_shuffle.py --arm knap:5.155 --smoke --out <results>/smoke2/knap_5.155.jsonl"
# for w in knap s0le, b in 4.548 5.155 5.357 5.762:
python -m rloop --root <rloop> job --exp E-0012 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install ... && python3 -u tests/rloop/e0012_shuffle.py --arm $w:$b --out <results>/raw/${w}_$b.jsonl"
python3 tests/rloop/e0012_analyze.py <results>     # CPU, seconds
```
Environment: L40S (default partition), image actquant:260518, transformers 4.51.3, bf16, Qwen3-8B, KIVI residual 128 and attention sink 8, as in `tests/rename_probe.py`.

## Sanity / known-answer tests
| Test | Result |
|---|---|
| The correct answer, recomputed from each rendered order's text, equals the generator's answer | passed for all 201 × 4 orders, before any decoding |
| Identical-order repeat returns the identical token | 1.000 for all 8 arms (201 prompts each) |
| A scripted constant-wrong-answer arm gets agreement 1 and accuracy 0 | passed (agreement 1.0, accuracy 0.0, counted as stable-wrong) |
| Prompt hashes are identical across arms | passed |
| First smoke run | **failed** before loading the model: the code word "falcon" is two tokens. Fixed by filtering the vocabularies to single tokens; the second smoke run passed |

## Results (one deterministic run per arm, 201 base prompts × 4 orders)
| Budget (GiB) | Archived winner | Agreement knap / s0le | Δ agreement (knap − s0le) [95 % CI] | Sign | Accuracy knap / s0le | Δ accuracy [95 % CI] | Stable-wrong knap / s0le |
|---|---|---|---|---|---|---|---|
| 4.548 | s0le | 0.823 / 0.763 | +0.061 [+0.018, +0.104] | knap (opposite) | 0.300 / 0.352 | −0.052 [−0.076, −0.029] | 109 / 78 |
| 5.155 | knap | 0.814 / 0.898 | −0.084 [−0.119, −0.050] | s0le (opposite) | 0.582 / 0.506 | +0.076 [+0.051, +0.102] | 44 / 74 |
| 5.357 | s0le | 0.902 / 0.767 | +0.135 [+0.096, +0.176] | knap (opposite) | 0.522 / 0.506 | +0.016 [+0.005, +0.029] | 70 / 31 |
| 5.762 | knap | 0.848 / 0.845 | +0.003 [−0.033, +0.040] | knap (match by sign) | 0.582 / 0.525 | +0.057 [+0.036, +0.082] | 48 / 54 |

- **Registered metric.** `budgets_with_shuffle_agreement_matching_archived_point_order` is **1**; the prediction was above 3. Three budgets have the opposite sign. No arm exceeds 0.98 agreement: the highest is 0.902.
- **Pilot subset** (first 32 prompts, orders o0 and o1). Its sign matches the archived winner at 0 of 4 budgets.
- **Per family.**
  - *kv*: accuracy is very low for every arm, from 0.005 to 0.217, so most kv answers are wrong.
  - *cls*: accuracy is 0.59–0.65 at 4.548 GiB and 0.94–0.95 at the other three budgets.
  - Most of the agreement differences come from the kv family. For example, at 5.357 GiB kv agreement is 0.840 for the knapsack and 0.576 for `s0le`.
  - Full per-family numbers are in `results/summary.json`.
- **Discordance.** These are prompts where the two arms' agreement differs, split by whether the more stable arm was also more accurate:

  | Budget (GiB) | Discordant prompts | More stable arm more accurate | More stable arm less accurate |
  |---|---|---|---|
  | 4.548 | 81 | 35 | 23 |
  | 5.155 | 57 | 13 | 36 |
  | 5.357 | 65 | 7 | 7 |
  | 5.762 | 59 | 9 | 26 |

  The geometry outputs from E-0011 do not exist yet, so the shared discordance analysis with them was not run.

## Deviations from the prereg
1. **Extended design run directly.** The prereg allows extending to about 200 prompts and four orders on timing grounds, and each arm took about 8–9.5 minutes. The registered pilot (32 prompts, 2 orders) is reported as a subset of the same decodes rather than as a separate run.
2. **New prompt manifest.** The prereg says to use "the same frozen manifest as the geometry test", but E-0011 has produced none. A new synthetic manifest was built here and frozen before any arm was decoded.
3. **Single-token vocabularies filtered at run time.** The code words and label letters were filtered to single tokens under the Qwen3 tokenizer. This changed the generator's vocabulary after the first, failed smoke run. No arm output existed at that point.
4. **One run per arm.** Decoding is greedy and deterministic, so there are no training seeds. The three "generator seeds" are prompt-generation seeds, pooled into one set of base prompts.

## Fix round 1 (response to audit round 0)
The audit raised two blocking issues. Neither one changed any statistic. `summary.json`, `metrics.json` and `per_prompt.csv` were regenerated, and each is byte-identical to the earlier version.

**1. Job logs reported missing.** All ten logs named in `results/jobs.jsonl` were already in `results/jobs/` (written 04:49–05:26). The auditor's view of the folder probably left out `.log` files, though this is not confirmed. Two changes make the logs easy to check:
- Each log is now also stored as plain text in `results/job_logs_txt/<job name>.txt`. No log contained an HF_TOKEN line.
- A new script, `code/e0012_reconcile_logs.py` (a copy of `search/tests/rloop/e0012_reconcile_logs.py`), checks every ledger entry against its log, the `archs.csv` row the log says was loaded, and the raw output file. Its output is in `results/job_log_reconciliation.json`.

All 10 jobs are consistent:

| Job (Slurm id) | Arm | Ledger rc | archs.csv idx (expected) | Row budget / memory | Log "done" prompts | Raw rows |
|---|---|---|---|---|---|---|
| 1701739 (smoke 1) | knap 5.155 | 1 | 7 (7) | 5.155:knap | — (AssertionError: "falcon" is 2 tokens, raised before any decoding) | 0 (no file) |
| 1702350 (manifest + smoke 2) | knap 5.155 | 0 | 7 (7) | 5.155:knap | 2 | 2 |
| 1702479 | knap 4.548 | 0 | 1 (1) | 4.548:knap | 201 | 201 |
| 1702481 | knap 5.155 | 0 | 7 (7) | 5.155:knap | 201 | 201 |
| 1702482 | knap 5.357 | 0 | 9 (9) | 5.357:knap | 201 | 201 |
| 1702483 | knap 5.762 | 0 | 13 (13) | 5.762:knap | 201 | 201 |
| 1702484 | s0le 4.548 | 0 | 0 (0) | 4.5468 GiB ≤ 4.548 | 201 | 201 |
| 1702485 | s0le 5.155 | 0 | 3 (3) | 5.1507 GiB ≤ 5.155 | 201 | 201 |
| 1702486 | s0le 5.357 | 0 | 4 (4) | 5.3423 GiB ≤ 5.357 | 201 | 201 |
| 1702487 | s0le 5.762 | 0 | 6 (6) | 5.7579 GiB ≤ 5.762 | 201 | 201 |

For every job the script also confirms four things:
- The log names the job's Slurm id.
- The row the log printed equals the `archs.csv` row, excluding `arch_json`, whose SHA-256 prefix is recorded instead.
- Every raw row carries the right `arm` field.
- Each production file has 201 unique prompts with 5 decoded orders each.

The status checks agree with the outcomes: the job with rc = 1 has a traceback and no output, and every job with rc = 0 has no traceback and a "done" line.

Some logs end with the docker message "rw layer snapshot not found". This comes from container cleanup after the Python process finished and does not affect the outputs.

**2. Truncated bar axes.** The earlier figure started its y-axes at about 0.713 for agreement and 0.250 for accuracy. This exaggerated the differences between arms. The new script `code/e0012_analyze_fix1.py` differs from `e0012_analyze.py` only in setting both y-axes to 0–1, and the figure was regenerated from the existing raw files.

**Fix-round command** (CPU job, 0 GPU-h, Slurm 1702855, 50 s, rc = 0):
```
python -m rloop --root <rloop> job --exp E-0012 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/e0012_reconcile_logs.py <results> && python3 -u tests/rloop/e0012_analyze_fix1.py <results>"
```

**Files changed outside the experiment directory:**
- New: `search/tests/rloop/e0012_analyze_fix1.py` and `search/tests/rloop/e0012_reconcile_logs.py`. The existing scripts were not edited.
- One dated pointer line appended to `search/PROJECT.md`, as the directives require.

## Files
- `results/job_log_reconciliation.json`, `results/job_logs_txt/`: job-log reconciliation (fix round 1).
- `results/raw/<arm>_<budget>.jsonl`: per prompt and order, the predicted token, correctness, top-1 vs top-2 log-prob margin, gold log-prob and prompt length.
- `results/per_prompt.csv`: per-prompt agreement, accuracy and stable-wrong flag, plus the five answers given.
- `results/summary.json`: all statistics, known-answer test results, and the pilot and primary designs.
- `results/metrics.json`: the registered metric for the engine's chart.
- `results/manifest.json`: the frozen prompts and vocabularies.
- `results/figures/agreement_accuracy.png`: the one figure, listed in `results/figures.yaml`.
- `results/jobs.jsonl`: measured compute.
- `code/`: copies of the two scripts, which live in `search/tests/rloop/`.
- **Compute.** 1.36 GPU-h measured, including the failed first smoke run (0.13 GPU-h). The cap was 8 GPU-h.
