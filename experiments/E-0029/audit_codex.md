E-0029, the census of archived key-value lookup failures and response-cap hits, passes re-audit. The repeated-record fix resolves the prior blocking finding, and the saved rows reproduce 143 verified splices across 40 random allocations. [OBS:experiment/code/e0029_census.py:88] [OBS:experiment/results/splice_rows.jsonl] The preregistered early-correct count remains zero across 3,162 eligible random-allocation answers and 16 eligible knapsack answers. That result applies to the archived answers at the three preregistered cutoffs. [OBS:experiment/prereg.md:39] [OBS:experiment/results/census_summary.json]

### Re-audit checks

- The splice parser now tests uniqueness by key and value. The previously excluded 5.155 GiB answer matches one source record shown twice, once in the context and once in a demonstration, and now counts as a verified splice. The new repeated-record regression case passed alongside all five planted splices, all five planted early-correct cap hits, and all five clean controls. [OBS:experiment/code/e0029_census.py:88] [OBS:experiment/results/splice_rows.jsonl:1] [OBS:experiment/results/sanity/sanity_result.json]
- The single census found **95 of 1,228** eligible lookup failures at **5.155 GiB** (7.7%) and **48 of 358** at **5.762 GiB** (13.4%), with 20 random allocations per budget. The knapsack baseline had zero splices in its one eligible lookup failure at 5.155 GiB and had no lookup failures at 5.762 GiB. The saved rows, reported metrics, and registered figure agree. This meets C-0110, the prediction that identifiable wrong-record splices exist. [OBS:experiment/results/splice_rows.jsonl] [OBS:experiment/results/metrics.json] [OBS:experiment/results/figures/census.png] [INFER]
- The full response-cap result file is identical before and after the fix. All 3,178 eligible rows matched their stored scores on full-output replay, and none scored correct at the first newline, first sentence end, or first 32 tokens where the cutoff applied. This leaves C-0111, the prediction that at least one eligible wrong capped answer was correct at an earlier cutoff, unmet in this census. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/results/cap_rows.jsonl] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/results/round0_pre_fix/cap_rows.jsonl] [INFER]
- Both fix-round jobs have matching engine records and source logs, with zero graphics processing units recorded. The preregistration hash still matches its lock, and the bundled script matches the fingerprint in the census summary and the external copy disclosed in the execution report. [OBS:experiment/results/jobs.jsonl:3] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/results/jobs/] [OBS:experiment/prereg.lock] [OBS:experiment/results/census_summary.json] [OBS:experiment/exec_report.md:72]

```verdict
pass: true
redesign: false
redesign_reason: ""
blocking: []
nonblocking:
  - "The original sanity job is charged 0.26 graphics processing unit hours in experiment/results/jobs.jsonl:1 even though it requested no accelerator and its source log shows none. Correct the accounting entry."
  - "The budget labels in experiment/exec_report.md:38 and experiment/code/make_figures.py:10 omit the unit. Label 5.155 and 5.762 as gibibytes (GiB)."
  - "The generated proof-of-concept page shows the corrected prediction values but retains a stale run-status line and a key-swapping diagram from a different design at experiment/poc.md:3 and :10. Update the status and replace the diagram with the archived-output census workflow."
prereg_deviations: []
```