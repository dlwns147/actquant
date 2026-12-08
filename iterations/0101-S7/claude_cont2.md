The readability gate passed and the full run is now going: 26 jobs (SLURM 1719312–1719337) are running detached. None of the prereg's predictions is measured yet.

- **Gate result:** FP16 long-arm M (the share of 32 document bundles where the model scores the original passage order above the swapped one) is 0.9688, or 31 of 32. The window is 0.55–0.97, so it passed by one bundle (0.0012 below the upper edge). The s0le configuration scored 0.5625, 0.7812 and 0.8594 at 4.548, 5.155 and 5.762 GB. There were no ties. The summary is in `results/gate_summary.json`.
- **One thing to know:** in the long prompts, FP16 and s0le at 5.155 and 5.762 GB answer "in order" for every prompt, original or swapped. Only the paired comparison of the two answers separates the orders.
- **Cost:** a configuration takes about 0.28 GPU-h at 128 bundles, so the full run should be about 7.5 GPU-h. With about 1.3 GPU-h already used, the total stays under the 16 GPU-h cap. That figure is extrapolated from the gate jobs.
- **Next call:** copy the outputs, then write and run the analysis (verdict join, concordance against measured J, bootstrap, copying/QA bridge, FP16 check, metrics and figures).

```exec-report
status: running
gpu_h_used: 1.3
results_dir: experiments/E-0032/results
sanity_test_passed: true
infeasible: false
deviations: ["model dtype is bfloat16, not the fp16 reference precision the prereg asks for; A/B logits are computed in float32 from the bf16 final hidden state", "job 1718490 (0.179 GPU-h) came from a foreground submission whose wrapper was killed by the tool timeout; its output is not used", "gate outputs were written under search/experiments/E-0032/results/gate and copied to results/gate"]
changed_files_outside_experiment: ["search/tests/rloop/t17_passage_order.py (new file, required by the prereg)"]
summary: "Readability gate passed (FP16 long M 0.9688 in [0.55, 0.97], 32 bundles); full run of 25 configurations plus FP16 on 128 bundles launched as 26 detached jobs; analysis not yet run."
```

~~~brief
**What changed.** E-0032 (passage-order ranking of compressed Qwen3-8B configurations) passed its readability check, and the full scoring run has started. FP16 put the original passage order above the swapped one in 31 of 32 long-context document bundles (0.969). The allowed window is 0.55 to 0.97.
**What was run.** The 32-bundle check scored the uncompressed reference and the s0le configuration at 4.548, 5.155 and 5.762 GB. In each bundle the model was asked whether two passages were in their original order, under both answer-label maps and at both prompt lengths. The full run now scores all 25 eligible configurations plus the reference on 128 bundles. Its scores will be compared with the current search metric J.
**Result.** In long prompts, the share of bundles ordered correctly was 0.969 for the reference. For s0le it was 0.563 at 4.548 GB, 0.781 at 5.155 GB and 0.859 at 5.762 GB. None of the prereg's predictions (concordance gain over J, its bounds, the copying and question-answering bridge, the FP16 reversal check) is measured yet.
**Checks.** The check passed, but only by one bundle below the upper limit. There were no tied scores. Long prompts were 13,049 to 13,127 tokens. The projected total cost, about 7.5 GPU-hours for the full run plus about 1.3 already used, is under the 16 GPU-hour cap.
**Caveats.** The model runs in bfloat16 instead of fp16, with answer logits computed in float32. In long prompts, the reference and the two larger s0le configurations answer "in order" for every prompt, so only the paired comparison separates the orders. The analysis code (verdict join, bootstrap) is not written yet.
~~~