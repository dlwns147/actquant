E-0015 ran to completion on CPU only (0 GPU-hours, two short jobs). It re-analysed the existing E-0012 outputs. All known-answer tests passed, and E-0012's agreement numbers were reproduced exactly. One of the five predictions held, two missed, and two could not be computed because E-0012 saved no 16-bit (FP16) answers.

**Predictions vs results** (Δ = knapsack − `s0le`; 201 items, one deterministic run per arm, 95% intervals from 2000 item resamples):

| Metric (claim) | Predicted | Observed |
|---|---|---|
| Same-wrong minus same-correct excess at 5.155 GiB (C-0050) | above 0 | **+0.142 [+0.091, +0.197]**. The more stable arm is `s0le`, and its accuracy is lower by 0.076. |
| Same excess at 5.762 GiB (C-0050) | above 0 | **−0.055 [−0.105, −0.007]**. The agreement gap is not significant here (+0.003 [−0.032, +0.039]), so the prereg's "more stable arm" is undefined. This value uses the point-estimate winner. |
| FP16-adjusted intercept at both budgets (C-0049) | below 0.01 | not estimable: no FP16 answers exist |
| Demonstration-order gap at 5.762 GiB (C-0051) | below 0.01 | **0.013** |

**Other results:**
- **Where the gap comes from:** at three budgets (4.548, 5.155, 5.357 GiB) the more stable arm's extra agreement is all same-wrong pairs. Almost all of it comes from the record-lookup (kv) prompts.
- **What the "wrong answers" are:** in the kv prompts, the repeated wrong output is nearly always " The", the first word of a sentence, rather than a wrong code word.
  - When outputs outside the answer vocabulary count as invalid, same-wrong pairs in kv fall to 0 for both arms at every budget.
  - That check was not preregistered. I added it after seeing the tokens and report it separately; it changes no primary number.
- **Gold-record position:** the middle-versus-edge contrast includes 0 at all four budgets. The kv − cls generator contrast excludes 0 at 4.548, 5.155 and 5.357 GiB but not at 5.762 GiB.
- **No coverage gaps:** all four budgets, both arms, both prompt families and all item rows are present.
- **Scoring:** two outputs have the right code word with a capital letter (" Shadow", " Velvet") but are scored wrong.

**Deviations from the prereg:**
- E-0012 did not store gold-record positions. I rebuilt them from its locked generator; the rebuilt prompts' hashes match E-0012's for all 201 items and all 4 orders.
- The prereg's own measure of the gold-minus-wrong logit gap was not computable, because E-0012 did not store the wrong token's log-probability.

No files outside `experiments/E-0015/` were changed. The full report is in `experiments/E-0015/exec_report.md`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0015/results
sanity_test_passed: true
deviations:
  - "Gold-record positions were not stored by E-0012; they were reconstructed with a verbatim copy of E-0012's locked generator and verified by matching all 4 order SHA-256 prefixes for all 201 items."
  - "At 5.762 GiB the agreement interval includes 0, so the prereg's more stable arm is undefined; sw_minus_sc_excess_5762 is computed with the point-estimate winner (knapsack)."
  - "C-0049 was not estimable because E-0012 stored no FP16 answers; its two metrics are omitted from metrics.json and only the planted-FP16 fixture was run."
  - "Logit reading A (gold minus repeated-wrong logit gap) is unavailable because the wrong-token log-prob was not stored."
  - "A supplementary, non-preregistered decomposition treating off-vocabulary outputs as invalid was added after inspecting raw tokens; all primary numbers are identical to the run without it."
  - "The all/cls/kv scopes, position profile and generator-contrast families each use their own item-bootstrap draws from one seed-0 stream (paired across arms within each)."
changed_files_outside_experiment: []
summary: "CPU decomposition of E-0012 outputs: excess same-wrong minus same-correct is +0.142 [+0.091,+0.197] at 5.155 GiB (s0le more stable, less accurate) and -0.055 [-0.105,-0.007] at 5.762 GiB (more stable arm undefined); C-0049 not estimable (no FP16 answers); cls gap at 5.762 GiB is 0.013; kv repeated-wrong outputs are almost all the token ' The'."
```

~~~brief
**What changed.** E-0015 (re-analysis of E-0012's shuffle outputs) ran. At 5.155 GiB, all of the extra shuffle agreement of the more stable configuration, `s0le` (the J-search pick), comes from repeating the same wrong answer. In the record-lookup prompts that "wrong answer" is almost always the word " The", not a wrong code word.

**What was run.** No new model runs: this is a CPU re-analysis (0 GPU-hours) of E-0012. E-0012 had Qwen3-8B with the knapsack baseline and `s0le` answer 201 synthetic prompts in 4 answer-preserving orders at four memory budgets. For each prompt, every pair of orders was labelled one of four ways: same correct answer, same wrong answer, different answers, or invalid. The knapsack and `s0le` were then compared on identical prompts. Two prompt types were analysed:
- in-context classification ("cls"), where the demonstrations are reordered;
- record lookup ("kv"), where the 240 records are reordered.

We also checked whether the gap depends on where the correct record sits in the list.

**Result.** Uncertainty ranges are 95% intervals over prompts.
- **Repeated wrong answers, 5.155 GiB.** The same-wrong share minus the same-correct share of the more stable arm's extra agreement is +0.142 (range +0.091 to +0.197); the prediction was above 0. `s0le` is more stable there, and its accuracy is 0.076 lower than the knapsack's.
- **Repeated wrong answers, 5.762 GiB.** The same quantity is −0.055 (range −0.105 to −0.007); the prediction was above 0. However, the two arms' agreement does not differ significantly at this budget (+0.003), so the prereg's "more stable arm" is not defined there.
- **4.548 and 5.357 GiB.** The extra agreement is also almost entirely same-wrong pairs, at +0.101 and +0.127 of the pair share. It comes mostly from the record-lookup prompts.
- **Fidelity to the 16-bit model (C-0049).** Cannot be computed: E-0012 never saved the 16-bit model's answers.
- **Document position (C-0051).** The knapsack-minus-`s0le` gap on the classification prompts at 5.762 GiB is 0.013; the prediction was below 0.01. The middle-versus-edge position contrast includes zero at all four budgets.
- **Raw tokens.** On record lookup, both arms' repeated wrong output is " The" on 70–99 of 99 prompts per arm and budget. If outputs outside the answer vocabulary are counted as invalid, repeated wrong code words drop to zero for both arms. That check was added after seeing the tokens and is not preregistered.

**Checks.**
- All three known-answer tests passed, and E-0012's agreement numbers were reproduced exactly.
- E-0012 did not save gold-record positions. They were rebuilt from its frozen prompt generator, with prompt hashes matching for all 201 prompts.
- E-0012's own uncertainty intervals differ slightly from ours (10,000 resamples there, 2,000 here).

**Caveats.**
- These are single deterministic runs per configuration on synthetic prompts.
- Record-lookup accuracy is very low for every configuration (0.5% to 22%), so on those prompts "agreement" mostly measures how consistently the model starts its sentence the same way.
- Two outputs had the correct code word capitalised (" Shadow", " Velvet") and were scored wrong.
- The per-token score gap between the correct answer and the repeated wrong one cannot be computed from what E-0012 stored.
~~~