The tie problem is fixed. The experiment is still incomplete, because I only fixed the crash and reran the one-item check. I didn't run the 32-bundle readability gate, the full run or the verdict-join and bootstrap analysis. `results/metrics.json` doesn't exist, so no prediction is measured.

**The fix.** The A/B logits are now computed in float32 from the final hidden state, which is still bfloat16. `source_offsets` now carries `conv_sorted_rank` and `anchor_prompt_id`. The change is in `search/tests/rloop/t17_passage_order.py`, which is a new file.

**The rerun.** The one-item check (job 20261204-143738_e57a45) exited 0 in 184 s and used 0.051 GPU-h. Its output is `results/one_item_fix1/s0le_5.155.jsonl`.
- **Ties gone:** all 8 records have distinct contrasts, and the paired score is 1.0 in all four length and label-map cases.
- **Small margins:** under label map 1 the original and swapped contrasts differ by only 0.002–0.011 (for example 0.4477 vs 0.4454 for short). That is one bundle, so I can't say whether it holds in general.

```exec-report
status: failed
gpu_h_used: 0.33
results_dir: experiments/E-0032/results
sanity_test_passed: false
infeasible: false
deviations: ["model dtype is bfloat16, not the fp16 reference precision the prereg asks for; A/B logits are computed in float32 from the bf16 final hidden state", "FP16 sanity arm, 32-bundle readability gate, full run and analysis not executed", "job 1718490 (0.179 GPU-h) came from a foreground submission whose wrapper was killed by the tool timeout; its output is not used"]
changed_files_outside_experiment: ["search/tests/rloop/t17_passage_order.py (new file, required by the prereg)"]
summary: "Fixed the bf16 logit ties (float32 A/B logits); the one-item rerun has all 8 contrasts distinct, but the readability gate, full run and analysis were not run, so no prediction is measured."
```

~~~brief
**What changed.** The tie problem in the E-0032 (passage-order ranking) one-item check is fixed. We still have no measurement on the research question.
**What was run.** The same one-item check as before: one document bundle on the s0le configuration at the 5.155 GB budget (seed 95), at short (152 tokens) and long (13,104 tokens) lengths, with both passage orders and both label maps. This time the answer logits were computed in float32.
**Result.** All 8 contrasts are now distinct, and the paired score is 1.0 in all four length and label-map cases. Under label map 1 the margins are small (0.002–0.011 logits). This is one bundle and one seed, so it is not a result on the prereg's predictions, and all of them stay unmeasured.
**Checks.** The field, memory-cap and token-length checks passed again. The FP16 sanity arm and the 32-bundle readability gate did not run.
**Caveats.** The model still runs in bfloat16 rather than the fp16 the prereg asks for. The small label-map-1 margins may still produce ties across many bundles. The verdict-join and bootstrap analysis code has not been written.
~~~