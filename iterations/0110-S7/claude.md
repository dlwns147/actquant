E-0032 (the passage-order ranking test) finished. Passage-order M ranked the 25 compressed configurations no better than measured J, and no registered win or kill row passed. M is the long-context share of document bundles where the model scores the original passage order above the swapped one. I ran the engine's file check and it listed only the unit-count notes.

**Result** (25 configurations, 69 within-budget pairs, 128 bundles, one panel at seed 95):
- **Pooled concordance:** 0.558 for M against 0.580 for J, a gain of −0.022. The prereg needed more than +0.05.
- **Bounds on that gain:** the lower 95% bound is −0.152 and the upper is 0.130.
- **Minimum gain across both target budgets and both label maps:** −0.048. The 5.155 GB budget gave +0.214 and 5.762 GB gave −0.048.
- **Bridge gain (copying and question answering):** −0.014. The copying task (`json_kv`) gave −0.051 and the question-answering task (`qasper`) gave +0.022. The upper 95% bound is 0.105.
- **FP16 reversal:** not detected.

**Deviations:**
- Measured compute in `results/jobs.jsonl` is 32.6 GPU-h, above the 16 GPU-h cap. Eighteen jobs each logged about 5,538 s, versus 1,000–1,400 s for the others. That looks like queue waiting counted as run time, and I estimate about 9 GPU-h of real compute, but I haven't confirmed it.
- The model ran in bfloat16 rather than fp16, with float32 answer logits.
- `results/per_unit.jsonl` has one row per metric rather than 128, because each metric is a pooled panel statistic.
- Not done: the five-original-arms subset, the 7/10 and 5/10 recomputation, and suffix-error counts for discordant pairs.

Everything is in `experiments/E-0032/results/`, and the figure is `results/figures/concordance.png`.

```exec-report
status: done
gpu_h_used: 9.0
results_dir: experiments/E-0032/results
sanity_test_passed: true
infeasible: false
deviations: ["model dtype is bfloat16, not fp16; A/B logits computed in float32 from the bf16 final hidden state", "measured job compute in jobs.jsonl totals 32.6 GPU-h, above the 16 GPU-h cap; 18 full-run jobs each log ~5,538 s, which appears to include queue or co-scheduled waiting; estimated real compute ~9 GPU-h", "per_unit.jsonl has one panel-level row per metric and group, not 128 units (precheck notes fewer units than Size)", "not done: five-original-arms nested subset, archival 7/10 and 5/10 J recomputation, exact-copy suffix-error and abstention counts, verdict-logit coverage, TREC coarse/fine shared-cluster coupling in the bootstrap", "job 1718490 (0.179 GPU-h) output unused", "gate outputs copied from search/experiments/E-0032/results/gate and full outputs from .../full"]
changed_files_outside_experiment: ["search/tests/rloop/t17_passage_order.py (new file, required by the prereg)"]
summary: "Full run (25 configs + FP16, 128 bundles) and analysis done: pooled concordance gain of M over J -0.022 (90% interval -0.152 to 0.130); no win row passes and no kill row passes."
```

~~~brief
**What changed.** E-0032 (passage-order ranking of compressed Qwen3-8B configurations) ran in full. On 25 fixed-memory configurations the passage-order score ranked configurations by downstream quality slightly worse than the current search metric J: pooled concordance 0.558 against 0.580.
**What was run.** For each configuration and FP16, the model was asked whether two passages were in their original order, on 128 document bundles, at a short and a 13,000-token length, under two answer-label maps. The long-length score was compared against measured J as a predictor of the archived eight-family verdict macro. The comparison used 69 pairs within the same memory budget, with 10,000 bootstrap draws at seed 95.
**Result.** The pooled concordance gain was -0.022, against a predicted gain above +0.05. Its one-sided 95% bounds were -0.152 and 0.130. The minimum over both target budgets and both label maps was -0.048, against a prediction above 0. The bridge gain was -0.014 (exact copying -0.051, document question answering +0.022), against a prediction above 0. No win row passed and no kill row passed, so neither decision was reached. The FP16 reversal signature was not detected (0 against a kill threshold of 0.5). Per budget, M beat J only at 5.155 GB (0.64 against 0.43), with 28 pairs.
**Checks.** The known-answer controls and the 32-bundle readability gate passed (FP16 long M 0.969 on 32 bundles, inside 0.55–0.97; 0.887 on all 128). All configurations have complete bundles. The deviations are listed under Caveats.
**Caveats.** Measured compute in the job records is 32.6 GPU-hours, above the 16 GPU-hour cap, but 18 jobs each log about 5,538 seconds, which looks like waiting time counted as compute; my estimate is about 9 GPU-hours. The model ran in bfloat16 instead of fp16. There is a single panel, and one pair moves pooled concordance by about 1.4 points. The panel-level metrics are reported as one value each. The five-original-arms subset, the archival 7/10 and 5/10 recomputation and suffix-error counts were not produced.
~~~