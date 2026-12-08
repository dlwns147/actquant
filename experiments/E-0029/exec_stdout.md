The audit fix is done and the recount finished: the random-allocation draws now have **143 verified splices** (126 before the fix), and there are still **0 early-correct cap hits**. The knapsack baseline gives 0 for both. The known-answer test passed with the new repeated-record case, and the engine precheck passed.

- **What a splice is:** a failed json_kv (key-value lookup) answer that starts with the first 8 characters of the correct value and ends with text found in exactly one other record.
- **Splices by budget:**
  - 5.155: 95 of 1,228 eligible failures (7.7%)
  - 5.762: 48 of 358 (13.4%)
  - All splice rows passed the token-hash check.
- **Effect of the fix:** treating repeated copies of the same record as one record cut the ambiguous, left-out rows from 51 to 16.
- **Early-correct cap hits:** none of the 3,162 eligible wrong answers that hit the response cap scored correct when cut at the first newline, first sentence end or first 32 tokens. Re-running the scorer on the full output matched the stored score on all 3,178 eligible rows (random draws plus knapsack). The scorer is not monotone: test cases show shortening can turn a 0 into a 1. Across 188,622 shortened stored outputs, that never happened.

The full report is in `experiments/E-0029/exec_report.md`, and the figure is `results/figures/census.png`. One directive asks for a pointer line in `search/PROJECT.md`, but the executor rules limit me to writing inside the experiment folder, so I did not add it.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0029/results
sanity_test_passed: true
infeasible: false
deviations: ["Round-0 sanity job's jobs.jsonl row was adopted by the engine with default gpus=1, gpu_h=0.26 although it ran on CPU partition cpu-max10 with no GPU.", "Fix round 1 (audit): splice and marker matches deduplicated by record identity (key, value); repeated-record regression case added to the known-answer test; round-0 outputs kept in results/round0_pre_fix/ (ambiguous rows 51 -> 16, verified splices 126 -> 143)."]
changed_files_outside_experiment: ["search/tests/rloop/e0029_census.py (new; edited in fix round 1)"]
summary: "After the audit fix: 143 verified json_kv splices in the random draws (95/1228 at 5.155, 48/358 at 5.762), 0 in the knapsack rows; 0 of 3162 eligible draw cap hits (16 knapsack) correct at an earlier boundary; scorer not monotone by construction, but 0 of 188,622 archive prefixes flip 0 to 1; known-answer test and precheck passed."
```

~~~brief
**What changed.** E-0029 (a recount of stored lookup failures) was rerun after the audit fix. There are 143 confirmed "splices" in the random-allocation outputs, up from 126 before the fix. There are still 0 wrong answers that hit the response cap after already being correct at an earlier cut-off point.
**What was run.** A computer-processor-only census (no GPU) of the 42 stored E-0022 output files: 20 random bit allocations per budget plus the two knapsack allocations, 25,200 rows in total. A splice is a failed key-value lookup answer that starts with the first 8 characters of the correct value and ends with text found in exactly one other record. Each wrong answer that hit the response cap was re-scored when cut at the first newline, the first sentence end and the first 32 tokens. The knapsack allocation's outputs, counted the same way, are the comparison. The fix treats repeated copies of the same key-value record as one record instead of several.
**Result.** The prediction was more than 0 splices; observed:
- 95 of 1,228 eligible failures (7.7%) at budget 5.155
- 48 of 358 (13.4%) at budget 5.762
- 0 in the knapsack outputs

The prediction was more than 0 early-correct cap hits; observed 0 out of 3,162 eligible random-allocation cases and 0 out of 16 knapsack cases. There is a single census, so seeds do not apply.
**Checks.**
- The known-answer test passed. All 5 fake splices were found, each with the right other record. The new repeated-record case was found. All 5 fake early-correct cap hits were found. None of the 5 clean controls was flagged.
- Re-scoring the full outputs reproduced the stored scores on all 3,178 eligible rows (random plus knapsack).
- The engine's file check passed.

Deviations: the fix itself; round-1 outputs are kept separately.
**Caveats.**
- 16 failures were left out as ambiguous.
- The scorer can in principle turn a wrong answer into a right one when it is shortened, so a 0 was possible to detect. Across 188,622 shortened stored outputs, this never happened.
- The engine's compute log still shows 0.26 GPU-hours for the first sanity job, although it ran without a GPU.
~~~