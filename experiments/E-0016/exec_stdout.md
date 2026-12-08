I fixed the audit's one blocking issue. I copied the E-0012 source files into E-0016 and re-checked the gate from those copies with a saved script. Every value in `results/gate_check.json` matches them, so the decision stands: E-0016 is cancelled unrun. E-0016 was the planned test of whether the knapsack baseline is more shuffle-stable than `s0le` on archived benchmark items. E-0012 was the synthetic shuffle-agreement probe its gate depends on.

**What the audit asked for.** The auditor could not see E-0012's result summary or audit record. They asked for both to be supplied and compared against `gate_check.json`, so a wrong file or a copying error could not cancel E-0016 by mistake.

**What I did.**
- **Copies.** `experiments/E-0016/results/upstream_E-0012/` now holds byte-identical copies of five E-0012 files: the result summary, the audit record, the preregistration and its lock, and the analysis script. It also holds the first lines of the E-0012 auditor's verdict (`pass: true`, no blocking issues). Each copy's sha256 matches the original file. The preregistration's hash also matches the hash stored in E-0012's lock file.
- **Right design.** The script reads only `primary_all_prompts_4_orders` (201 prompts, each in 4 orders), the design E-0012's preregistration locks. It does not read the 32-prompt pilot.
- **Archived winners.** Three separate sources give the same winners: s0le at 4.548 and 5.357 GiB, knapsack at 5.155 and 5.762 GiB. The sources are E-0012's summary, the `PRED_WIN` constant in its analysis script, and the C-0042 prediction text in the claims ledger. C-0042 is the hypothesis that answer stability under shuffling explains benchmark wins.
- **Comparison.** `experiments/E-0016/code/verify_gate.py` compared each budget's values against `gate_check.json`: both agreement rates, their difference, the 95% interval, the sign and the archived winner. It also compared the overall falsifier fields and the audit record. 0 of 35 checks differ.
- **Result.** The stability order is opposite to the archived winner at 3 of 4 budgets (4.548, 5.155 and 5.357 GiB), and the rule needs 2. The highest agreement of any arm is 0.902, so the "every arm above 0.98" part of the rule is not met; it isn't needed. The verification ran on a SLURM CPU node (job 1703032, exit code 0, 0 GPU-hours). Its output is in `results/gate_verification.json`.

**Something to know about the job ledger.** My first submission of this job asked for no GPU on the default L40S partition. The scheduler refused to start it, so I cancelled it after about 10 minutes. It never ran, but `results/jobs.jsonl` records it with exit code 0, because the job wrapper doesn't distinguish a cancellation. The report says so.

**The two non-blocking audit notes.** The report now explains that `sanity_test_passed: false` means "not run because of the gate", not "failed". It also notes that the preregistration's predictions block leaves out the both-correct comparison at 5.155 GiB. Nothing was measured, so neither changes the decision.

I wrote only inside `experiments/E-0016`: the new script and copies, the verification output, the job ledger and logs, and an updated `exec_report.md`.

```exec-report
status: blocked
gpu_h_used: 0.0
results_dir: experiments/E-0016/results
sanity_test_passed: false
deviations: []
changed_files_outside_experiment: []
summary: "Cancelled unrun by the prereg gate; fix round 1 re-derived the gate from byte-identical E-0012 copies (sha256-matched) with code/verify_gate.py: 0/35 mismatches vs gate_check.json, 3 of 4 budgets opposite to the archived winner, falsifier met; reproduction test not run (gate), 0 GPU-h."
```

~~~brief
**What changed.** The audit's only blocking issue is fixed. E-0016 (rerunning archived benchmark items under shuffling to test claim C-0053, that the knapsack baseline is more stable than the s0le search pick on the same items) stays cancelled before any run. We have now checked that the cancellation rests on the right E-0012 (synthetic shuffle-agreement experiment) files, copied correctly.

**What was run.** One short CPU-only job. We copied E-0012's result summary, audit record, preregistration and analysis script into E-0016, with matching file hashes. A saved script then re-derived the gate decision from those copies and compared it field by field with the values used to cancel. The archived winners at each budget were checked against three separate sources: E-0012's summary, its analysis script, and the C-0042 (shuffle stability explains benchmark wins) prediction in the claims ledger.

**Result.** 0 of 35 compared fields differ. The stability order of the two configurations is opposite to the archived benchmark winner at 3 of 4 memory budgets: 4.548, 5.155 and 5.357 GiB. The cancellation rule needs 2 or more. E-0012 passed its own audit, so the gate holds and E-0016 stays cancelled. The three E-0016 predictions remain unmeasured.

**Checks.** The 98% reproduction test was not run, because the gate cancelled the experiment first. It neither passed nor failed. There were no deviations from the preregistration, and compute used was 0 GPU-hours.

**Caveats.** The job ledger also lists a first submission that never ran, recorded with exit code 0. It was cancelled after the scheduler refused to start a no-GPU job on a GPU partition. The preregistration lists three of the four main comparisons as formal predictions; the both-correct comparison at 5.155 GiB is missing. That does not affect this outcome. The cancellation still depends entirely on E-0012, which used synthetic prompts, not the benchmark items themselves.
~~~