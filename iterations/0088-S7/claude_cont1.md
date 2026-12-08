E-0029 is finished. Among the failed key-value lookup answers in the random-allocation draws, there are **126 verified splices**. Among the wrong answers that hit the response cap, **none** was correct at an earlier cut-off point. The knapsack baseline gives 0 for both. The known-answer test and the engine's file check (`precheck`) both passed.

- **Splices:** a splice is an answer that starts with the first 8 characters of the correct value and ends with text found only in one other record. At budget 5.155 there are 83 out of 1,202 eligible failures (6.9 %); at budget 5.762 there are 43 out of 349 (12.3 %).
- **Cap hits:** 3,162 eligible wrong answers that hit the cap were re-scored at the first newline, the first sentence end and the first 32 tokens. None scored correct.
- **Scorer check:** built test cases show the scorer *can* turn a 0 into a 1 when the output is shortened, so the 0 is a real count. Across 188,622 shortened versions of the stored outputs, that never happened.
- **Deviation:** the engine logged 0.26 GPU-hours for the sanity job, but the job requested no GPU and ran on the CPU partition. The prereg allows 0 GPU-hours.

Details are in `experiments/E-0029/exec_report.md`, and the figure is `experiments/E-0029/results/figures/census.png`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0029/results
sanity_test_passed: true
infeasible: false
deviations: ["Sanity job (Slurm 1717618, CPU partition cpu-max10, QOS nogpu, no GPU request) was run in the foreground and the tool timed out during container cleanup; the job finished rc 0 with SANITY PASS, and the engine adopted its jobs.jsonl row with a default gpus=1, gpu_h=0.26 although no GPU was requested (prereg budget 0 GPU-h)."]
changed_files_outside_experiment: ["search/tests/rloop/e0029_census.py (new)"]
summary: "Census of 42 E-0022 files (25,200 rows): verified json_kv splices draws=126 (83/1202 at 5.155, 43/349 at 5.762), knapsack=0; verified early-correct cap hits draws=0/3162, knapsack=0/16; scorer non-monotone on constructed probes but 0/188,622 archive prefixes flip 0->1; known-answer test passed."
```

~~~brief
**What changed.** E-0029 (a count over stored outputs of lookup splices and of answers that were already correct before hitting the response cap) ran. Among the failed key-value lookup answers in the random-allocation draws, 126 are verified splices: the answer starts with the correct record's value and ends with text found only in another record. None of the 3,162 wrong answers in the draws that hit the cap was correct at an earlier cut-off point.
**What was run.** A CPU-only script went through all 42 stored E-0022 output files: 40 random-allocation draws, 20 at each of the 5.155-bit and 5.762-bit budgets, plus the two knapsack baseline files. That is 25,200 answers in total. It rebuilt each prompt and checked it against its stored hash. It then looked at every failed key-value lookup answer for a splice. It also re-scored every wrong answer that hit the cap at three cut-off points: the first newline, the first sentence end and the first 32 tokens. The knapsack rows were counted the same way as the baseline.
**Result.**
- Verified splices in the draws: 126; the prediction was above 0. That is 83 of 1,202 eligible failures (6.9 percent) at budget 5.155 and 43 of 349 (12.3 percent) at budget 5.762.
- Verified splices for the knapsack: 0, from a single lookup failure.
- Answers correct at an earlier cut-off in the draws: 0 of 3,162 eligible cap hits; the prediction was above 0.
- The same count for the knapsack: 0 of 16.
- This is a single complete count over the files, not repeated runs with different seeds.
**Checks.**
- The known-answer test passed: 5 of 5 fake splices and 5 of 5 fake early-correct answers were found, and none of 5 clean controls was flagged.
- Every prompt matched its stored hash, and re-scoring the full outputs reproduced every stored score.
- The scorer can turn a wrong answer into a right one when the output is shortened (shown on built test cases), so the zero count is not just a property of the scorer. Across 188,622 shortened versions of the stored answers, it never did.
- The engine logged 0.26 GPU-hours for the sanity job, although the job requested no GPU and ran on the CPU partition.
**Caveats.**
- 51 lookup failures were excluded as ambiguous: the ending text was not unique to one record.
- 7 cap hits that ended on a genuine stop token were excluded.
- The splice count only covers answers whose start and ending can each be traced to a single record. Among eligible failures, 970 had the correct marker but no unique foreign ending, and 455 had no correct marker at all.
~~~