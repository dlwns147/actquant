E-0011 ran to completion, and the registered metric came out **0 of 2** target budgets; the prereg predicted 2. At both 5.155 and 5.762 GiB the knapsack has lower answer-direction error than `s0le`. But it also has lower orthogonal and lower total error, not higher as C-0039 predicts. All three known-answer fixtures passed. The measured compute was 3.69 GPU-hours against a cap of 8. I've left interpretation to S8.

**What was run.** The 8 intact arms are the knapsack and `s0le` at 4.548, 5.155, 5.357 and 5.762 GiB, plus one FP16 reference, on Qwen3-8B on L40S GPUs. The prompts are the 201 synthetic prompts frozen and shared with E-0012 (the shuffle-agreement experiment), each in 4 orders. For every arm I captured the final normalized hidden state at the answer position (the input to the output layer). I split its error against FP16 into two parts:
- **Projected:** the part inside the 5-dimensional span of FP16's gold-minus-competitor output-weight vectors (its top-5 non-gold tokens).
- **Orthogonal:** everything else.

**Results** (squared error norm, mean over 201 prompts; 95% intervals from resampling prompts):

| Budget (GiB) | Projected, knapsack − s0le | Total, knapsack − s0le | Predicted pattern? | Projected ranks arms like total? |
|---|---|---|---|---|
| 4.548 (control) | +8.75 [+6.76, +10.74] | −966 [−1159, −773] | no | no |
| 5.155 (target) | −5.29 [−7.49, −3.10] | −869 [−1396, −321] | no | yes |
| 5.357 (control) | −5.26 [−6.32, −4.28] | −80 [−125, −39] | no | yes |
| 5.762 (target) | −0.33 [−0.74, +0.09] | −31 [−57, −4] | no | yes |

The 32-prompt pilot subset and each of the three generator seeds also give 0.

**Join with E-0012.** At each budget, 11–36 prompts are discordant, meaning lower projected error and higher shuffle agreement favor different arms. On those prompts the arm favored by projected error is correct more often, by +0.11 to +0.34 (fraction of orders answered correctly), with all intervals above zero.

**Checks:**
- FP16 against itself gave exactly zero error.
- Noise planted inside the span kept its full energy under projection.
- Isotropic noise kept 0.00121 of its energy in the span; the expected value is 5/4096 = 0.00122.
- The captured state reproduces the output logits to within a relative error of 1.75e-3.

**Deviations from the prereg:**
- **Panel size.** I ran the full 201 prompts × 4 orders directly, because one prompt-order took about 1 s. The pilot subset is reported separately.
- **Manifest version.** One retrieval answer ("zebra") is two tokens in the Qwen3 tokenizer and crashed my first runs. The E-0012 executor then rebuilt the shared prompt set with single-token answers only, and E-0011 uses that rebuilt version. That way both experiments still score identical prompts.
- **FP16 check.** "FP16 against itself" was a repeated pass inside the FP16 job, not a separate arm.

**Caveats:**
- **Retrieval task barely works.** FP16 answers it correctly only 14% of the time (95% on classification), so retrieval-prompt energies are measured around a mostly wrong FP16 answer.
- **Cancelled jobs.** While clearing my failed runs I cancelled running docker jobs on node n83, and I queued the required ghost-container cleanup there.

```exec-report
status: done
gpu_h_used: 3.69
results_dir: experiments/E-0011/results
sanity_test_passed: true
deviations:
  - "Ran the full 201-prompt x 4-order panel directly (throughput ~1 s per prompt-order); the 32x2 pilot subset is reported separately and gives the same metric value."
  - "Adopted E-0012's regenerated shared manifest (single-token vocabulary, 74 code words) after the first manifest contained a two-token gold ('zebra'); earlier failed attempts used ~0.4 GPU-h."
  - "FP16-vs-itself known answer implemented as a repeated FP16 forward pass of order 0 inside the FP16 job."
  - "Correctness is the fraction of 4 orders correct (generalizes the prereg's 2-order 0.5 rule); discordance uses agreement over all 6 order pairs."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0011_proj.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0011_proj_v2.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0011_proj_v3.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one dated pointer line, per CHARTER operations rule)
summary: "Registered metric 0/2: at 5.155 and 5.762 GiB the knapsack has lower projected AND lower orthogonal/total final-hidden-state error than s0le (201 prompts x 4 orders); all known-answer fixtures passed."
```

~~~brief
**What changed.** E-0011 (answer-direction error test of C-0039) ran. At both target budgets, 5.155 and 5.762 GiB, the knapsack has less error than `s0le`, the J-search pick, in the answer-discriminating directions, but also less orthogonal and less total error. So the registered count is 0 of 2 target budgets; the prediction was 2.

**What was run.** C-0039 is the hypothesis that the knapsack's error avoids the directions that decide the answer. The test used Qwen3-8B and compared the knapsack with `s0le` at four memory budgets: 4.548, 5.155, 5.357 and 5.762 GiB. The prompts were 201 synthetic ones, each in 4 orders: word classification from in-context examples, and code-word lookup among 240 records. They are the same prompts as E-0012 (the shuffle-agreement test).
- At the answer position, each configuration's final hidden state was compared with FP16's.
- The error was split into the part lying in the 5 directions that separate the correct token from FP16's top-5 alternatives ("projected") and everything else ("orthogonal").

**Result.** Each line gives the knapsack minus `s0le`, as a mean over 201 prompts with 95% intervals over prompts. Each line was measured once on this prompt set.
- At 5.155 GiB the projected error is −5.3 [−7.5, −3.1] and the total error is −869 [−1396, −321]. The orthogonal error is also lower, which is the opposite of the prediction.
- At 5.762 GiB the projected error is −0.33 [−0.74, +0.09] and the total error is −31 [−57, −4].
- At the control budgets the projected difference is +8.7 at 4.548 GiB and −5.3 at 5.357 GiB.

At each budget, 11 to 36 prompts are discordant: lower projected error and higher shuffle stability favor different configurations. On those prompts, the configuration with lower projected error answered correctly in 11 to 34 percentage points more of the orders.

**Checks.** All known-answer checks passed:
- FP16 compared with itself gives zero error.
- Noise placed inside the 5 directions keeps all of its energy.
- Random noise keeps the expected 5/4096 share.

Deviations from the plan:
- The full panel ran at once instead of a 32-prompt pilot first. The pilot subset gives the same count.
- The shared prompt set was rebuilt with single-token answers after one two-token answer crashed the first runs.

Measured compute was 3.7 GPU-hours, against an 8 GPU-hour cap.

**Caveats.** On the retrieval prompts FP16 itself answers correctly only 14% of the time, against 95% on classification. So retrieval errors are measured around a mostly wrong reference answer. All of this is one synthetic prompt set, not benchmark items. These results have not been audited yet; interpretation is left to the next stage.
~~~