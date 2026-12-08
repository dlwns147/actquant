**What changed.** Both problems the auditor raised for E-0011 (the test of whether the knapsack's hidden-state error avoids the answer-deciding directions) are fixed. The main result did not change: 0 of 2 target budgets show the predicted pattern, where the prediction was 2.

**What was run.** No new GPU jobs. One CPU job re-ran the analysis on frozen copies of the inputs. A local bookkeeping script rebuilt the job history.
- **Missing logs.** The job logs had always existed. The audit packager skips files ending in `.log`, so the auditor never saw them. They are now also saved as `.log.txt` copies, together with a table that gives each job's Slurm id, script version, return code, run time, GPU-hours and failure cause.
- **Unexplained extra job.** One extra smoke-test submission from 03:55 had no record. It was killed while still waiting in the queue and never ran, so it used no GPU time.
- **Failed attempts.** 18 attempts failed. The first 9 hit an answer word ("zebra") that the Qwen3 tokenizer splits into two tokens. The next 9 failed because the shared prompt file changed format while they were queued.
- **Join with E-0012 (the shuffle-agreement experiment).** The secondary comparison now reads hash-pinned copies of E-0012's files. It stops if any prompt is duplicated or missing, if a prompt does not match, or if a correctness flag disagrees with the correct answer. All of these checks pass.

**Result.** Unchanged from the first report:
- **Answer-direction error, knapsack minus `s0le` (the J-search pick):** −5.3 at 5.155 GiB and −0.33 at 5.762 GiB. Total error is also lower for the knapsack: −869 and −31. These are mean squared norms over 201 prompts × 4 orders, one run per configuration.
- **Discordant prompts** (where lower answer-direction error and higher shuffle stability favor different configurations): the configuration with lower answer-direction error was correct in +11 to +34 percentage points more of the orders, using E-0012's predictions. Using only E-0011's own predictions gives +13 to +33. The two experiments' predictions agree on 96.5–99.6 % of prompt-orders.

**Checks.** All known-answer tests still pass. The failed-attempt compute is corrected to 2.6 GPU-hours, not "about 0.4". Total measured compute is 3.7 GPU-hours against an 8 GPU-hour cap.

**Caveats.**
- The cluster does not allow this user to read Slurm's accounting records (`sacct`). Compute figures come from timestamps written inside each job. For four cancelled jobs they come from the submitting wrapper's clock, which includes queue time and so overstates GPU use.
- Peak GPU memory was not recorded.
- Everything uses one synthetic prompt set. Retrieval prompts are a weak reference: FP16 answers them correctly only 14 % of the time.

_E-0011 executed by claude. Codex audit: PASSED after 2 round(s); compute 3.69 GPU-h (measured). Interpretation happens in S8._
