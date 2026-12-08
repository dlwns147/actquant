I fixed all three blocking issues from the first audit of E-0015 (a CPU-only re-analysis of E-0012's shuffle-agreement outputs) and re-ran the script through the job command. Only the reporting changed: every statistic in `decomposition.json` is identical to the previous run, which I checked programmatically.

**Changes**
1. **Undefined primary metric at 5.762 GiB.** At this budget the agreement difference between knapsack and `s0le` is +0.003 [−0.032, +0.039], so the prereg's "more stable arm" is undefined. `sw_minus_sc_excess_5762` is now left out of `metrics.json`; the script writes that metric only when the agreement interval excludes 0. `decomposition.json` now has `primary_excess_SW_minus_SC` (null here), the fixed-direction descriptive contrast knapsack − `s0le` of ΔSW − ΔSC (−0.055 [−0.105, −0.007]), and a note. Line 1 of `exec_stdout.md` now gives the correct tally: 1 met, 1 missed, 3 not estimable.
2. **Position figure.** The figure title and `figures.yaml` now say EXPLORATORY and that the registered position test is not estimated. Each panel shows the middle-minus-edge contrast with its 95 % interval. I removed the "roughly flat" wording and added that an interval spanning 0 does not show a flat profile. A new `C0051_status` entry records which C-0051 quantities are registered, exploratory or not estimated.
3. **Step 0 coverage.** `step0_schema.json` now lists the missing FP16 arm under `coverage_gaps` and routes it to design review (S1). The damaged arm is optional in the prereg, so it is listed as absent but not counted as a gap.

**Run notes.** My first resubmission left out the CPU partition flags. It waited on a GPU partition and never started, and I cancelled it with `scancel`. Its `jobs.jsonl` record shows rc 0 and 618 s, but that was queue time only and no analysis ran. The real run is job `20261203-062915_ce4e1b` (46 s, rc 0, 0 GPU-h). The pre-audit `decomposition.json` and `metrics.json` are kept in `results/logs/`. `exec_report.md` has a new "Changes after audit round 0" section, and the Step 0 table, predictions table and deviations have been corrected to match.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0015/results
sanity_test_passed: true
deviations:
  - "Gold-record positions were not saved by E-0012; the registered position assessment is not estimated, and a profile from positions reconstructed with E-0012's locked generator (hashes match for all 201 items x 4 orders) is reported as exploratory only."
  - "At 5.762 GiB the prereg's more stable arm is undefined (agreement interval contains 0), so sw_minus_sc_excess_5762 is not estimable and is omitted from metrics.json; a fixed-direction knapsack-minus-s0le descriptive contrast is kept in decomposition.json."
  - "E-0012 has no FP16 arm: recorded as a coverage gap routed to design review (S1); C-0049 is not estimable and only its fixture was run."
  - "Logit reading A (gold-minus-repeated-wrong gap) is unavailable because the wrong token's log-prob was not stored."
  - "A supplementary decomposition that treats off-vocabulary outputs as invalid was added after seeing raw tokens; it is not preregistered and changes no primary number."
  - "One resubmission was sent to a GPU partition by mistake, never started, and was cancelled; its jobs.jsonl record reflects queue time only."
changed_files_outside_experiment: []
summary: "Audit round 0 fixes applied (reporting only, statistics unchanged): registered predictions 1 met (5.155 GiB SW-SC excess +0.142), 1 missed (cls delta 0.013 vs <0.01), 3 not estimable; FP16 arm absence recorded as coverage gap; position profile labelled exploratory."
```

~~~brief
**What changed.** The E-0015 analysis (a breakdown of E-0012's shuffle-agreement difference into same-correct, same-wrong and different-answer pairs) was corrected after its first audit. Its numbers are unchanged, but the outcome is now reported correctly: one registered prediction met its threshold, one missed, and three cannot be estimated.

**What was run.** The same CPU-only script reread E-0012's stored outputs from two compressed Qwen3-8B configurations: the knapsack baseline and `s0le`. The data are 201 synthetic prompts, each in 4 orders, at four memory budgets. Only the reporting was changed: which numbers count as the preregistered results, how the position figure is labelled, and how the missing 16-bit reference is recorded.

**Result.**
- At 5.155 GiB, `s0le` is the more stable configuration. Its extra agreement comes from repeating wrong answers: the same-wrong minus same-correct excess is +0.142 (95 % interval +0.091 to +0.197, one deterministic run per configuration, 2000 item resamples). The prediction was above 0, so it is met.
- At 5.762 GiB the two configurations' agreement does not differ (+0.003, interval −0.032 to +0.039). That means "the more stable configuration" is undefined, so the prediction cannot be estimated. As a description only, knapsack minus `s0le` is −0.055.
- The agreement difference on demonstration-order prompts at 5.762 GiB is 0.013. The prediction was below 0.01, so it is missed.
- The two fidelity-to-16-bit predictions cannot be estimated.
- Whether repeated wrong answers drive the gap at both target budgets is still unresolved.

**Checks.**
- All three known-answer tests passed, and E-0012's agreement values were reproduced with zero error.
- E-0012 has no 16-bit (FP16) reference run. The prereg counts a missing run as a coverage gap, so the question of adding one goes back to design review; the prereg estimates about 37 GPU-hours for that rerun.
- E-0012 did not save gold-record positions, so the registered position test was not run. The position figure uses reconstructed positions and is now labelled exploratory.

**Caveats.**
- There is one run per configuration, and the intervals cover only variation across items.
- In the record-lookup prompts, the repeated "wrong answer" is almost always the word " The" rather than a wrong code word. This bears on what "repeated wrong answers" means here.
- One job was submitted to the wrong partition by mistake and cancelled before it started. Its job record shows queue time only.
~~~