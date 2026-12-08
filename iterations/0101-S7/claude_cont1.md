The one-item check ran, but the experiment is incomplete. I didn't run the sanity test, the 32-bundle readability gate, the full run or any prediction metrics. The report is in `experiments/E-0032/exec_report.md`.

I wrote the new entry point `search/tests/rloop/t17_passage_order.py`. Job 1718776 ran it on arm `s0le`, budget 5.155, seed 95, and it exited 0 in 359 s (0.0997 GPU-h). It produced every expected field, in `results/one_item/s0le_5.155.jsonl`. The long prompt was 13,104 tokens, inside the 12,000–14,000 band. Memory was 5,530,530,720 bytes against a cap of 5,535,139,102.

Two problems:
- **Logit ties:** the model runs in bfloat16 rather than the fp16 the prereg asks for, and logits land on a 0.125 grid. Under label map 1, both presentations got identical contrasts at both lengths, so those paired scores were ties (0.5). One bundle can't show whether this holds across bundles.
- **Source offsets:** `conv_sorted_rank` is None in the records, so source offsets are only partly recorded.

My last command ended with an unneeded `rm -f /dev/null`, which printed a permission error. The report file was written before it ran.

```exec-report
status: failed
gpu_h_used: 0.28
results_dir: experiments/E-0032/results
sanity_test_passed: false
infeasible: false
deviations: ["model dtype is bfloat16, not the fp16 reference precision the prereg asks for", "readability gate, FP16 sanity arm and full run not executed", "job 1718490 (0.179 GPU-h) came from a foreground submission whose wrapper was killed by the tool timeout; its output is not used"]
changed_files_outside_experiment: ["search/tests/rloop/t17_passage_order.py (new file, required by the prereg)"]
summary: "One-item check passed field coverage, but label-map-1 contrasts tie under bf16 logits; no readability gate, sanity test or full run was done, so no prediction is measured."
```

~~~brief
**What changed.** E-0032 (passage-order ranking) now has a working scoring script, and its one-item check ran. We still have no measurement on the research question.
**What was run.** One document bundle on the s0le configuration at the 5.155 GB budget (seed 95). It was scored at a short length (152 tokens) and a long length (13,104 tokens), with both passage orders and both answer-label maps.
**Result.** Every required field was produced, and memory stayed under the cap. With label map 0, the original order scored higher than the swapped order at both lengths (paired score 1.0). With label map 1, the two orders had identical scores at both lengths (paired score 0.5). No prediction is measured: concordance gain, bounds and bridge gains are all unmeasured, with zero bundles beyond this one and no seeds beyond 95.
**Checks.** The field and cap checks passed. The known-answer tests on synthetic contrasts passed inside the script. The FP16 sanity arm and the 32-bundle readability gate did not run. The model ran in bfloat16 instead of fp16, which departs from the prereg.
**Caveats.** The 0.125 logit resolution may produce many ties and weaken the metric. Computing the final logits in float32 is the proposed fix, and I have not tested it. One bundle is too little to judge. The cost projection of about 8 GPU-h for 25 configurations is extrapolated from this single bundle.
~~~