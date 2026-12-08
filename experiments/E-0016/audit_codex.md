E-0016 (the archived-item shuffle-stability experiment) was correctly cancelled before model evaluation. E-0012 (the audited synthetic shuffle experiment) found that the more shuffle-stable configuration was the archived benchmark loser at three of four memory budgets. Two reversals were sufficient to cancel. [OBS:experiment/prereg.md] [OBS:experiment/results/upstream_E-0012/prereg.md] [OBS:experiment/results/upstream_E-0012/summary.json] The cancellation is independently checkable from the supplied files. The CPU verification job has a ledger entry and saved output, but its cited execution log is missing from the audit package. [OBS:experiment/results/jobs.jsonl] [OBS:experiment/results/jobs/] [OBS:experiment/results/gate_verification.json]

### Gate and numerical checks

The upstream audit records a pass. Its analysis script selects orders 0 through 3 for the primary design, and its summary records 201 base prompts. The table uses that design, with one deterministic run per configuration at each budget. Differences are the knapsack baseline’s agreement rate minus the `s0le` search pick’s rate, expressed in percentage points. [OBS:experiment/results/upstream_E-0012/audit.json] [OBS:experiment/results/upstream_E-0012/e0012_analyze_fix1.py] [OBS:experiment/results/upstream_E-0012/summary.json]

| Memory budget | Difference from the two stored rates | Archived winner | Ranking reversed? |
|---|---:|---|---|
| 4.548 GiB | +6.053 percentage points | `s0le` | Yes |
| 5.155 GiB | −8.375 percentage points | Knapsack | Yes |
| 5.357 GiB | +13.516 percentage points | `s0le` | Yes |
| 5.762 GiB | +0.332 percentage points | Knapsack | No |

All four differences and signs agree with the cancellation record. At 5.762 GiB the 95% interval includes zero, but the locked rule counts signs, and the other three budgets already cross the cancellation threshold. The highest arm agreement was 90.216%, so the separate condition requiring every arm to exceed 98% was false. [OBS:experiment/results/gate_check.json] [OBS:experiment/results/upstream_E-0012/summary.json] [OBS:experiment/results/upstream_E-0012/prereg.md]

### Conformance and scope

The gate precedes item sampling, checkpoint loading, the one-item smoke test, and the requirement that each arm reproduce at least 98% of its archived answers. None of those steps ran. The registered metric arrays are empty and the figure manifest is empty, consistent with zero benchmark runs and zero GPU-hours. There is consequently no downstream arm comparison to assess for compute matching, leakage, or evaluation-mode errors. C-0053 (the hypothesis that knapsack is more stable on the same archived items at equal original correctness) remains unmeasured. [OBS:experiment/prereg.md] [OBS:experiment/exec_report.md] [OBS:experiment/results/metrics.json] [OBS:experiment/results/figures.yaml] [OBS:experiment/results/jobs.jsonl]

The executor reports that all writes stayed inside the experiment directory. The supplied snapshot has no before-and-after change record with which to verify that declaration independently. [OBS:experiment/exec_stdout.md] [INFER]

```verdict
pass: true
blocking: []
nonblocking:
  - "Job provenance is incomplete. Line 2 of experiment/results/jobs.jsonl cites a stdout log for CPU verification job 1703032, but experiment/results/jobs/ contains only submission scripts. The wrapper receipt and saved verification JSON support completion, and the upstream files independently establish the cancellation. Include the cited log to make the reported execution fully auditable. [OBS:experiment/results/jobs.jsonl] [OBS:experiment/results/jobs/] [OBS:experiment/results/fix1.submit.out] [OBS:experiment/results/gate_verification.json]"
  - "Line 1 of experiment/results/jobs.jsonl records exit code zero for submission 1702968, which the executor reports was cancelled while pending. A ledger consumer could count two completed verifications. Record the scheduler state as cancelled before start and leave the process exit code unset. [OBS:experiment/results/jobs.jsonl] [OBS:experiment/exec_report.md]"
  - "Line 80 of experiment/code/verify_gate.py labels a prompt-count check as also verifying four orders, and lines 83–88 derive a decision without comparing it to the stored decision field. Both properties agree on direct inspection here. Rename the count check and explicitly compare the stored and derived decisions so future verification output describes its coverage accurately. [OBS:experiment/code/verify_gate.py] [OBS:experiment/results/upstream_E-0012/e0012_analyze_fix1.py] [OBS:experiment/results/gate_check.json]"
  - "The predictions block beginning at line 11 of experiment/prereg.md omits the both-correct comparison at 5.155 GiB, although the primary design specifies it. Cancellation prevented any effect on measurement. Include all four comparisons in any future registration of this design. [OBS:experiment/prereg.md]"
  - "The exec-report block in experiment/exec_stdout.md encodes the skipped reproduction test as sanity_test_passed: false. The prose correctly explains that the gate stopped execution before testing. A machine-readable not_run status would distinguish a skipped test from an observed failure. [OBS:experiment/exec_stdout.md] [OBS:experiment/exec_report.md]"
prereg_deviations: []
```