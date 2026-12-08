E-0009 stopped at the preregistered sensitivity gate before any GPU scoring, so C-0040 (module precision thresholds cause benchmark damage) is still untested. The checks before that passed. But the planned analysis can't detect even a large planted cutoff effect, so I cancelled the 9 discovery GPU jobs while they were still pending, which used 0 GPU-hours.

**Checks that passed (CPU):**
- **Memory accounting:** my reconstruction matches all 50 reported arm memories (largest relative error 1.1e-5, tolerance 0.5%).
- **Sealed design:** four randomly generated inventories (two per budget), each with 16 permutations that keep deployed memory exactly. Modules covering widths 2, 3 and 4 in both splits: 280 at 5.155 GiB, 142 at 5.762 GiB. No collinear module pairs remain.
- **Known-answer checks:** a noiseless planted cutoff was recovered exactly (module and cutoff, 3 of 3 trials per budget). Neither control produced a threshold win.
- **GPU smoke test (L40S):** duplicate FP16 runs gave identical tokens and margins, so paired damage was zero. Speed is about 18 min per configuration. The test caught a bug in my scorer: it didn't count the `"\n\n"` token as end-of-answer, so every answer was marked incomplete. I fixed it in `e0009_probe.py`. Re-scored with the fix, FP16 is 8 of 8 correct.

**Why it stopped:** the full analysis was simulated on the sealed design, 24 runs per cell. "Success" is both simultaneous lower bounds above zero at one budget.

| Planted effect | 5.155 GiB success | 5.762 GiB success |
|---|---|---|
| none / raw-linear 10 pp | 0% | 0% |
| cutoff effect, 2 / 5 / 10 pp | 0% | 0% |
| cutoff effect, 20 pp | 12% | 8% |

There were no false positives, but no effect size up to 20 pp reaches 80% power. The planted module usually is selected. The problem is that searching over up to three modules with only 16 configurations adds spurious modules. The raw-width control fitted on those same modules then absorbs most of the cutoff effect. Detail and the power figure are in `experiments/E-0009/exec_report.md` and `results/figures/power.png`.

**Things to know:**
- The smoke job's compute (about 0.1 GPU-hours) is missing from `jobs.jsonl`. My local wrapper stopped at a 10-minute shell limit; the log is in `results/jobs/`.
- `metrics.json` has empty lists because no hold-out results exist.
- I added a pointer line to `search/PROJECT.md`.

```exec-report
status: blocked
gpu_h_used: 0.1
results_dir: experiments/E-0009/results
sanity_test_passed: true
deviations:
  - "Stopped at the preregistered sensitivity gate before GPU scoring: simulated power to meet the success condition at one budget was at most 12% (20 pp planted knee) and 0% at 2-10 pp; discovery GPU jobs cancelled while pending."
  - "Stop-token rule in e0009_probe.py fixed after the smoke test ('\\n\\n' token was not treated as a stop); smoke rows not rerun."
  - "Implementation choices left open by the prereg: cutoffs {3,4}; nonnegativity by excluding combinations with negative OLS coefficients; Bonferroni percentile simultaneous intervals; K/V group size 128 in generated inventories; assumed simulation noise scales."
  - "Archive configurations assigned to budget bands by reconstructed memory; smoke job compute not recorded in jobs.jsonl (wrapper hit a shell time limit)."
changed_files_outside_experiment:
  - search/tests/rloop/e0009_lib.py
  - search/tests/rloop/e0009_design.py
  - search/tests/rloop/e0009_sim.py
  - search/tests/rloop/e0009_probe.py
  - search/tests/rloop/e0009_fit.py
  - search/tests/rloop/e0009_eval.py
  - search/PROJECT.md
summary: "CPU gate, memory check (max rel err 1.1e-5), sealed design and known-answer checks passed; the sensitivity simulation showed at most 12% power even for a 20 pp planted knee, so GPU scoring was not run."
```

~~~brief
**What changed.** E-0009 (does a per-module precision cutoff predict wrong answers at a fixed memory budget?) stopped at its preregistered sensitivity check. The planned analysis almost never detects a cutoff effect even when one is planted, so no configuration was scored on the GPU. Claim C-0040 (crossing a few module precision thresholds causes benchmark damage) remains untested.

**What was run.**
- On CPU, without reading any benchmark data:
  - Checked how widths are distributed in the 10,520-configuration archive and the five search arms that do not use the knapsack.
  - Reproduced the archived memory accounting.
  - Generated two random bit inventories per budget (5.155 and 5.762 GiB), each reshuffled 16 ways while keeping memory exactly the same.
  - Checked that a planted cutoff is recovered.
  - Simulated the full analysis on synthetic wrong-answer data to measure its detection power.
- One GPU smoke test on one episode.

**Result.** The preregistered success condition needs both lower bounds above zero at each budget, and is met at a single budget:

| Planted effect | Success rate per budget |
|---|---|
| None | 0% |
| 2, 5 or 10 percentage points of extra wrong answers | 0% |
| 20 percentage points | 12% at 5.155 GiB, 8% at 5.762 GiB |

- No planted size up to 20 points reaches the usual 80% detection rate.
- There were no false positives.
- The planted module is usually found. The power is lost because the three-module search on only 16 configurations picks up extra spurious modules, and the comparison model built on the same modules' raw widths then absorbs most of the cutoff effect.

**Checks.**
- The memory reconstruction matches all 50 reported values (largest relative error 0.001%).
- Planted cutoffs were recovered exactly in noise-free tests.
- In the smoke test, two FP16 reference runs gave identical outputs, and the reference answered all 8 queries correctly.
- The smoke test found a scoring bug (the end-of-answer newline token was not recognised), which is now fixed.
- Deviation: GPU scoring was not run, by the prereg's own rule.

**Caveats.**
- The power numbers rest on assumed noise levels in the simulation (episode and query difficulty spread) and on 24 simulated runs per setting, which is coarse.
- About 0.1 GPU-hours of smoke-test compute is not in the measured job record.
- Testing C-0040 now needs a redesign. The simulation points to two ways in: more configurations per inventory, or a smaller module search.
~~~