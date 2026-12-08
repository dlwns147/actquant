# E-0009 execution report (round 2, after audit rounds 0 and 1): module precision cutoffs at fixed precision

## Summary
E-0009 asks whether a frozen per-module precision cutoff (a "knee") predicts wrong answers better than two controls. The task is a semantic label-binding task for Qwen3-8B at 16,384 tokens, and the test compares redistributions of one bit inventory at 5.155 GiB and at 5.762 GiB. The two controls are constant mean precision, and a linear model on the raw widths of the same modules. Target claim: C-0040, "crossing a few module precision thresholds causes benchmark damage".

Audit round 0 found that the analysis implemented in round 0 differed from the preregistered one in three ways:
- it summed separate shortfalls instead of taking the largest one;
- it allowed a 4-bit cutoff that has no configurations above it;
- its leave-one-out criterion did not refit centering inside each fold.

Round 1 implements the registered analysis, adds known-answer cases that separate a maximum from a sum, and reruns the CPU sensitivity grid with 100 simulated runs per cell instead of 24. The new known-answer checks all pass.

The corrected analysis still fails the sensitivity gate. No planted knee up to 40 percentage points (pp) of extra wrong answers reaches 80 % power at either budget. The per-budget success rate peaks at 62 % at 5.155 GiB and 12 % at 5.762 GiB. Under the prereg rule "a structural failure goes back to design", no task responses were collected, so C-0040 remains untested by this experiment.

Measured compute is 0.19 L40S GPU-hours, all from the measured attempt of the smoke test. The upper bound is 0.42 GPU-hours. It adds a requeued first smoke attempt whose allocation time is unknown, and a short window in which a cancelled discovery job could in principle have started. Queue evidence shows that the nine discovery GPU jobs were PENDING and were then cancelled before starting.

Round 2 (this round) changes only provenance and accounting. No analysis code, simulation or result changed. See "Changes made in response to audit round 1".

## Changes made in response to audit round 1
The single blocking finding was that the measured-run provenance was incomplete. Each part of it is listed with the change made:

| Audit request | What was done | Where |
|---|---|---|
| Supply the original runtime logs | All 30 SLURM output files that exist are in `results/jobs/`. They are listed with sha256, size, mtime and their T0/T1 in-allocation markers in `results/provenance/log_manifest.json`. These include the second design job (1701667, `20261203-035926_230e57_design.log`) and the smoke test (1701694, `20261203-040023_0429f4_smoke.log`). The nine discovery jobs have a submission script but no output file, because none of them started (next rows). No other log of these jobs exists: the cluster wrapper `cpu_job.sh` is run with `bash`, not `sbatch`, so its own `#SBATCH -o` line is inactive. | `results/jobs/`, `results/provenance/log_manifest.json` |
| Append clearly identified recovered records for the two jobs with no ledger row | Two rows were appended to `results/jobs.jsonl`, one for design job 1701667 and one for smoke job 1701694. Each has `"recovered": true`, `recovered_by`, `recovered_at`, `recovery_basis`, `"rc": null` and `"exit_state": "unknown"`. Each row's `secs` is the in-allocation time T1 − T0 (1,255 s and 687 s), and `gpu_h` is 0 and 0.190833. The 37 original rows are byte-identical to before: the sha256 of the first 37 lines equals that of the saved copy `results/provenance/jobs.jsonl.before_round2`. The script is idempotent; a second run appended nothing. | `code/e0009_recover_rows.py`, `results/jobs.jsonl` |
| Cancellation or accounting evidence for the nine discovery submissions | SLURM accounting can no longer answer. `sacct` is root-only (`-rwx------ root`), and `scontrol show job` returns "Invalid job id" for all 12 relevant ids (`results/provenance/slurm_query.txt`). The remaining primary record is the round-0 executor's session transcript. `code/e0009_evidence.py` extracts from it, verbatim, every squeue/scancel call and output that names an E-0009 job. Each excerpt keeps the transcript's sha256, the line numbers and the timestamps (`results/provenance/transcript_excerpts.jsonl`). At 04:42:25 KST, 11 s after submission, `squeue` listed all nine ids (1702224–1702232) as PENDING, with names matching the ledger rows one to one. At 04:42:31 KST, `scancel 1702224 … 1702232` was issued, and an immediate `squeue` filtered on `disc_` returned nothing. | `results/provenance/transcript_excerpts.jsonl` (lines 526→527 and 537→538 of transcript `7f6ac5d5…`) |
| Do not treat a missing log as proof that a job never started | `code/e0009_provenance.py` now uses three values for `started`. It is true if the output file has a T0 marker. It is false only if the transcript shows the job PENDING, then shows a later scancel that removed it from the queue, and no output file exists. Otherwise it is unknown. Each job's allocation is reported as measured, as a point estimate with an upper bound, or as null. For a cancelled pending job the point estimate is 0 s. The upper bound runs from the last PENDING observation to the wrapper's return (about 30 s per job). The wrapper's rc = 0 for these jobs is the exit status of `sbatch --wait`, not a job exit code, and is labelled as such. | `code/e0009_provenance.py`, `results/provenance.json` |
| Mark unrecoverable allocation times and exit states unknown | Exit code is unknown for 1701667 and 1701694 (the sbatch script does not echo it). Both logs end with the end marker and have no traceback. For the nine discovery jobs, the final SLURM state is unknown from SLURM itself and is inferred as cancelled while pending. One new gap was found in the transcript: smoke job 1701694 was requeued. At 04:09:30 KST squeue showed it COMPLETING on node n86 with 0:00 elapsed. Its output file did not exist at 04:09:32. It was PENDING again at 04:19:44. The surviving output file covers only the second attempt (04:37:35–04:49:02). The first attempt's allocation time is unknown. It is bounded by submission (04:00:23) to the last COMPLETING observation (04:09:35), 552 s = 0.153 GPU-hours, and is counted only in the upper bound. | `results/provenance.json` (`earlier_attempt`), smoke row `note` in `jobs.jsonl` |

Commands (local, seconds of CPU, not run through the job command because they are bookkeeping, not experiment compute): `code/run_round2.sh`.

## Changes made in response to audit round 0

| Audit finding | Change | Where |
|---|---|---|
| Wrong predictor (sum of separate shortfalls with separate coefficients) | The predictor is now x = max over the selected (module j, cutoff c_j) of max(0, c_j − w_j). It has one coefficient constrained to be ≥ 0, plus an intercept. Discovery, the frozen fit and held-out prediction all use it. | `code/e0009_lib.py`: `max_shortfall`, `fit_nonneg`, `discover`, `predict` |
| Ineligible 4-bit cutoff | A candidate (module, cutoff) now needs configurations below, at and above the cutoff in both splits (`candidates`). With admissible widths {2, 3, 4}, only cutoff 3 qualifies. The check counts 0 candidates at cutoffs 2 and 4 at both budgets, and 280 (5.155 GiB) and 142 (5.762 GiB) at cutoff 3. These equal the sealed eligible-module lists. | `e0009_lib.py`: `CUTS = [3]`, `supported`, `candidates`; `e0009_known.py` |
| Leave-one-out (LOO) leakage | For every left-out configuration, the intercept and the constrained coefficient are refitted from the other 15 configurations. The empty model uses the training-fold mean. The vectorised criterion (`loo_fast`) matches an explicit per-fold reference (`loo_explicit`) on 300 random models per budget, with maximum relative difference 6.0e-16 (5.155 GiB) and 4.3e-16 (5.762 GiB). A nonempty model must have a positive full-data coefficient; a coefficient of 0 is the empty model. | `e0009_lib.py`; `results/design/known_answer.json` |
| Known-answer case for max vs sum; full decision in known answers | Four checks were added in `code/e0009_known.py`: a predictor unit test, a two-module max knee, a sum-model comparison, and the full bootstrap decision on every noiseless case (described below). | `code/e0009_known.py`, `results/design/known_answer.json` |
| Figure mislabelled | The title now says "simulated sensitivity of the corrected analysis". Each curve is named after its lower-bound event. Module recovery is drawn only for knee runs, so there is no recovery point at 0 pp. | `code/e0009_figures.py`, `results/figures.yaml`, `results/figures/power.png` |
| Provenance incomplete | `code/e0009_provenance.py` reconciles every job from the in-allocation time markers in the SLURM logs and writes `results/provenance.json`. | see "Compute and provenance" |

The four checks added to `code/e0009_known.py`:
- **Predictor unit test.** A configuration with two crossings predicts the same value as one with a single crossing.
- **Two-module max knee.** The pair is chosen so that its crossing pattern on the 16 discovery configurations is unique among all eligible single modules and pairs.
- **Sum-model comparison.** A sum-of-shortfalls model with separate coefficients is fitted on the same data, to show that the case separates a maximum from a sum.
- **Full bootstrap decision.** The noiseless cases now go through the bootstrap decision as well as the point gains.

Non-blocking items addressed in code (none of these scripts has been run on GPU responses yet):
- **Probe resume.** `e0009_probe.py` now resumes only rows that share the same scorer hash, split, episode count and manifest.
- **Evaluation mode.** `e0009_probe.py` now calls `model.eval()` explicitly.
- **Strict readers.** `e0009_fit.py` and `e0009_eval.py` now read probe outputs through `load_runs` and `resp_mat`. These require exactly one record per expected configuration and exactly one observation per (episode, query). They also require the gold labels to match the paired FP16 reference, and they reject mixed scorer versions.

Not addressed in round 1, and still open in round 2:
- the corrected smoke test was not rerun;
- model, tokenizer and dtype revisions were not recorded;
- per-source coverage counts were not added.
All three matter only once GPU scoring resumes.

## What was run (round 1)
All commands ran from the repository root through the job command, on the `cpu-max10` partition with QOS nogpu, 4 CPUs and 32 GB memory. The exact script is `code/run_round1.sh`. The scripts are executed from `search/tests/rloop/` (inside the docker image, working directory `search/`). They are byte-identical copies of the files in `code/`.

1. `e0009_known.py --manifest results/design/manifest.json --out results/design/known_answer.json --B 500`: the known-answer checks on the sealed design matrices.
2. `e0009_sim.py --budget {5.155, 5.762} --cond {null 0, raw 10, knee 2/5/10/20/40} --reps 100 --B 500`: 14 jobs.
   - The simulation model is unchanged from round 0. Wrong answers are paired across configurations through shared episode and query difficulty.
   - The base wrong rate is 0.410 at 5.155 GiB and 0.012 at 5.762 GiB (historical s0le rates). FP16 has a wrong rate of 0.
   - A planted knee adds δ pp to the wrong-answer probability when the planted module is at 2 bits.
   - Success means both Bonferroni-simultaneous lower bounds at that budget are above 0 (quantile 0.05/8).

The sealed design was not regenerated. `results/design/manifest.json` still has sha256 `5d3856a2f2470a175478e9b39b797325f25685e4b18e775a6a779d3d8bfe85a7`. With cutoff 3 only, the sealed design has no aliased cutoff-3 or raw-width columns among eligible modules in either split (checked in `known_answer.json`).

Round-0 outputs are kept for reference in `results/round0/`: the code, the 24-run simulation JSONs, the known-answer file and the figure.

## Results

### Known-answer checks (`results/design/known_answer.json`): pass at both budgets

| Case (noiseless) | 5.155 GiB | 5.762 GiB |
|---|---|---|
| Single knee at cutoff 3, 3 random eligible modules: exact module and cutoff recovered | 3 / 3 | 3 / 3 |
| Same cases: both bootstrap lower bounds > 0 | 3 / 3 | 1 / 3 |
| Two-module max knee: both modules and cutoffs recovered | yes (modules 157, 306) | yes (121, 240) |
| Held-out MSE of the recovered max model / of a sum model fitted on the same discovery data (response units²) | 0.0 / 0.99 | 0.0 / 1.02 |
| Raw-linear control (damage = −2 × width): threshold win (both point gains > 0, or both lower bounds > 0) | no (gain over raw −0.36) | no (gain over mean −1.66; gain over raw +0.12, lower bound −2.22) |
| Mean-only control: threshold win | no (empty model selected) | no (empty model selected) |

Notes on these checks:
- **Change to the "threshold win" definition.** Round 0 counted a raw-linear "win" as a positive point gain over raw widths alone. Round 1 defines a win as beating both controls, which matches the decision rule. At 5.762 GiB the noiseless raw-linear case has a positive point gain over raw widths (+0.12) but a negative gain over the mean. Under the round-0 point criterion it would have been flagged.
- **Pair identifiability on 16 discovery configurations.** A pair's combined crossing pattern is unique for only 5,791 of 39,060 eligible pairs (14.8 %) at 5.155 GiB, and 3,661 of 10,011 (36.6 %) at 5.762 GiB. In a first attempt the two-module case drew a non-unique pair, and discovery returned a different pair with an identical pattern and zero LOO error. The reported case therefore uses a pair with a unique pattern.

### Crossing counts in the sealed design (factual)
This counts the configurations, out of 16, in which an eligible module sits at 2 bits, i.e. below cutoff 3:

| Budget | Split | Median | Range |
|---|---|---|---|
| 5.155 GiB | discovery | 7 | 1–13 |
| 5.155 GiB | hold-out | 6.5 | 1–14 |
| 5.762 GiB | discovery | 3 | 1–7 |
| 5.762 GiB | hold-out | 3 | 1–7 |

### Sensitivity simulation (`results/sim/*.json`, `results/figures/power.png`): 100 runs per cell

| Planted effect | 5.155: both LBs > 0 | 5.155: LB over mean > 0 | 5.155: LB over raw > 0 | 5.155: planted module selected | 5.762: both LBs > 0 | 5.762: LB over mean > 0 | 5.762: LB over raw > 0 | 5.762: planted module selected |
|---|---|---|---|---|---|---|---|---|
| none (null) | 0.00 | 0.00 | 0.01 | — | 0.00 | 0.00 | 0.00 | — |
| raw-linear 10 pp | 0.00 | 0.00 | 0.01 | — | 0.00 | 0.01 | 0.01 | — |
| knee 2 pp | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 0.35 |
| knee 5 pp | 0.00 | 0.00 | 0.01 | 0.21 | 0.01 | 0.04 | 0.03 | 0.79 |
| knee 10 pp | 0.01 | 0.03 | 0.01 | 0.74 | 0.04 | 0.21 | 0.25 | 0.93 |
| knee 20 pp | 0.21 | 0.72 | 0.25 | 0.99 | 0.08 | 0.22 | 0.37 | 0.99 |
| knee 40 pp | 0.62 | 0.81 | 0.75 | 1.00 | 0.12 | 0.23 | 0.54 | 1.00 |

LB means lower bound.

- **False positives.** 0 of 100 under the null and 0 of 100 under the raw-linear control, at each budget.
- **Smallest knee detectable with 80 % power.** None up to 40 pp, at either budget. This compares with a predicted (preregistered) need for 80 % power at the planted size.
- **Joint decision.** The preregistered decision needs all four lower bounds, across both budgets. That joint event was not simulated. Because the two budgets use independent data, its probability is at most the smaller per-budget rate: 0.12 at 40 pp. Under independence it is the product, 0.62 × 0.12 ≈ 0.07.
- **Model size selected.** With a planted knee of at least 20 pp, discovery chose exactly one module in 97–100 % of runs. Under the null it chose 2 or 3 modules in 96 % (5.155 GiB) and 94 % (5.762 GiB) of runs (`k_hist` in each JSON).
- **Ceiling.** At 5.762 GiB the simulated base wrong rate is 0.012, close to the FP16 ceiling of 0 wrong answers. This budget is recorded as ceiling-limited, as the prereg asks.

## Deviations from the prereg
1. **Stopped at the sensitivity gate before GPU scoring.** This follows the prereg rule for a structural failure found before GPU work. No discovery or hold-out responses exist, and the s0le crossing inspection was not done.
2. **Implementation choices the prereg left open:**
   - cutoff 3 only (forced by the below/at/above support rule);
   - a nonempty model needs a strictly positive full-data coefficient;
   - LOO tie tolerance of 1e-9 relative;
   - Bonferroni percentile intervals;
   - K and V group size fixed at 128 in the generated inventories;
   - assumed simulation noise scales: standard deviation 1 logit for episode and query difficulty, and 0.15 for configuration;
   - 100 simulated runs and 500 bootstrap replicates per cell;
   - an extra 40 pp cell to look for the 80 %-power point.
3. **"Threshold win" in the known-answer controls redefined** as beating both controls (see the notes under the known-answer checks).
4. **The design reads the s0le allocation (unchanged from round 0).** `e0009_design.py` read s0le's allocation, only to ensure that no generated configuration equals it. It did not read any responses.
5. **Stop-token rule fixed after the smoke test; the smoke test was not rerun.** As a result, the stored smoke rows still carry the old `extra_token` labels.

## Compute and provenance (`results/provenance.json`, from `code/e0009_provenance.py`; round 2)
The sources are listed in order of authority:
1. the in-allocation markers `__RLOOP_T0` / `__RLOOP_T1`, which each sbatch script echoes inside the allocation;
2. a slurmstepd `CANCELLED AT` line in an output file;
3. verbatim squeue/scancel outputs from the executor transcript (`results/provenance/transcript_excerpts.jsonl`);
4. the wrapper rows in `jobs.jsonl`.

SLURM accounting is not available: `sacct` is root-only, and scontrol no longer knows these ids (`results/provenance/slurm_query.txt`).

| Job(s) | Ledger row (`jobs.jsonl`) | Started? | Allocation (point / upper bound) | Exit state |
|---|---|---|---|---|
| First design job, 1701642 (CPU) | wrapper row, rc 1 | yes (T0 03:57:39 KST) | 66 s / 67 s (T0 to the log's cancel time 03:58:45) | CANCELLED (log line; scancel issued by the executor) |
| Second design job, 1701667 (CPU) | **recovered row** (appended in round 2) | yes | 1,255 s, measured | unknown (end marker reached, no traceback, exit code not echoed) |
| Smoke test, 1701694 (L40S, 1 GPU) | **recovered row** (appended in round 2) | yes; **requeued once** | measured attempt 687 s = 0.191 GPU-h; first attempt unknown, ≤ 552 s = 0.153 GPU-h | unknown (end marker reached, no traceback, exit code not echoed) |
| 12 round-0 simulations (CPU) | wrapper rows | yes | measured from markers | unknown (end marker reached) |
| 9 discovery jobs, 1702224–1702232 (L40S, 1 GPU each) | wrapper rows, rc 0 (exit status of `sbatch --wait`), 42 s each | **no**: PENDING at 04:42:25 KST, scancel at 04:42:31, gone from the queue afterwards, no output file | 0 s / about 30 s each (last PENDING observation to wrapper return) | unknown from SLURM; inferred cancelled while pending |
| 15 round-1 CPU jobs | wrapper rows, rc 0 | yes | measured from markers | unknown (end marker reached) |

**Totals:**
- GPU, point estimate: **0.191 L40S GPU-hours** (measured smoke attempt only).
- GPU, upper bound: **0.420 GPU-hours**. This is 0.191, plus 0.153 for the requeued first smoke attempt, plus 9 × about 0.0084 for the discovery jobs' start window.
- GPU, ledger sum (`jobs.jsonl`): **0.296 GPU-hours**. This is 0.105 of queue time recorded by the wrapper for the nine cancelled discovery jobs, plus 0.191 from the recovered smoke row. The ledger is therefore above the point estimate and below the upper bound. Existing rows were not edited.
- No GPU job has an unbounded unknown allocation.
- CPU: about 4.5 job-allocation-hours (point estimate), each job using 4 CPUs.
- The cap was 64 GPU-hours.

## Files changed outside the experiment directory
Each of these is a byte-identical copy of the corresponding file in `code/`:
- `search/tests/rloop/e0009_lib.py`
- `search/tests/rloop/e0009_sim.py`
- `search/tests/rloop/e0009_known.py` (new)
- `search/tests/rloop/e0009_fit.py`
- `search/tests/rloop/e0009_eval.py`
- `search/tests/rloop/e0009_probe.py`
- `search/tests/rloop/e0009_design.py` (round 0, unchanged)

`code/e0009_figures.py`, `code/e0009_provenance.py`, `code/e0009_evidence.py`, `code/e0009_recover_rows.py`, `code/run_round1.sh` and `code/run_round2.sh` exist only in the experiment directory. Round 2 changed no file outside the experiment directory. It read the executor transcripts under `~/.claude/projects/` without modifying them.

**Environment:** SLURM; docker image actquant:260518 (numpy, Python 3.11); cpu-max10 for the CPU work; L40S for the round-0 smoke test; transformers 4.51.3.
