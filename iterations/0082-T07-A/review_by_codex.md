E-0022 (random compression allocations versus the knapsack baseline) found **zero winners among 20 draws at each memory budget**. Recomputing the paired scores from the 600 first-panel items reproduced the engine’s **KILL** call for C-0038, the claim that at least 10% of allocations in each tested band match or beat the knapsack on that panel. [OBS:E-0022] C-0046, the claim that at most 1% win at each budget, **remains open**. Zero wins in 20 draws gives a one-sided 95% upper bound of 13.91% per budget, leaving substantial room above 1%. [INFER]

### Results from the raw scores

Each Qwen3-8B allocation used a 16K context and spent within 0.05 GiB below its budget. I paired each draw with its budget’s knapsack by task, cluster, and input hash. All 42 configurations had the same 600 items, with 100 clusters per task. The table gives the six-task score difference in percentage points. The spread is the sample standard deviation across 20 allocations drawn with the indicated seed. All scoring used seed 0. [OBS:experiment/results/p1/] [OBS:experiment/prereg.md]

| Budget | Allocation seed | Knapsack score | Draw minus knapsack, mean ± SD | Closest draw | Resamples with zero winners |
|---|---:|---:|---:|---:|---:|
| 5.155 GiB | 515501 | 435/600 | −20.59 ± 3.62 points | Draw 05, 352/600, −13.83 points | 2,000/2,000 |
| 5.762 GiB | 576201 | 456/600 | −9.33 ± 3.33 points | Draw 13, 434/600, −3.67 points | 1,995/2,000 |

The largest mean deficit was on JSON key-value retrieval. The other five tasks also favored the knapsack on average at both budgets. [OBS:experiment/results/p1/]

| Mean draw minus knapsack, percentage points | 5.155 GiB | 5.762 GiB |
|---|---:|---:|
| JSON key-value retrieval | −60.90 | −18.20 |
| Natural Questions | −8.95 | −8.85 |
| TriviaQA | −18.20 | −6.50 |
| HotpotQA | −13.35 | −11.55 |
| Banking77 | −10.40 | −3.05 |
| CLINIC150 | −11.75 | −7.85 |

### Claim decisions

**C-0038 — refuted for the preregistered first-panel comparison.** A tie counted as a win. Refutation required zero winners at both budgets and joint reproduction in at least 80% of within-task cluster resamples. The saved bootstrap counts give **1,995/2,000 joint zeroes (99.75%)**. Each of the other five resamples produced one winner at 5.762 GiB. The support rule required at least six confirmed winners per budget and at least 80% reproduction. No draw qualified for confirmation. [OBS:experiment/prereg.md] [OBS:experiment/results/analysis/bootstrap_W.npz] Under the hypothesis of at least 10% detectable winners in **each** band, the probability of observing both zero counts is at most \(0.9^{40}=1.48\%\). This joint test rejects the conjunction while leaving the individual 95% bounds at 13.91%. [INFER]

**C-0046 — open.** Refutation required at least two draws at one budget to tie or beat the knapsack on both disjoint panels, with at least two first-panel winners in 80% of resamples. There were zero nominees, so second-panel scoring was skipped. The preregistration had no support rule for C-0046. The engine’s experiment-level KILL was triggered solely by C-0038. [OBS:experiment/prereg.md] [OBS:experiment/results/analysis/nominees.json] [OBS:results_inbox/E-0022/verdict.json]

### Checks and limits

The audit passed the toy uniformity, band-count, and exact-byte checks. Rebuilding the first panel reproduced its fingerprint, and the panel checks found zero overlap with historical items or between panels. Self-comparisons gave exactly zero. A planted +2.00-point shift was recovered at +2.00 points, inside its 95% interval of −1.33 to +5.17 points. A repeated allocation reproduced all 600 scores and generated token sequences. The 20-item archived replay matched prompt hashes, decoded outputs, and token counts. Archived token IDs were unavailable for a sequence-level comparison. These checks make a pairing or scoring bug an unlikely explanation for the zero counts. [OBS:experiment/audit_codex.md] [OBS:experiment/results/panels.json] [OBS:experiment/results/analysis/analysis.json] [INFER]

The executor’s winner counts agree with the raw scores. Its “exact” prevalence limit is a binomial Clopper–Pearson bound. The requested finite-population calculation would agree at the displayed precision given the recorded band sizes. The smoke test used one item per task from the completed panel, two CPU jobs lost wrapper records during restarts, the analysis ran locally, and both second-panel baseline runs were omitted. None enters the first-panel count. The job ledger totals 26.38639 GPU-hours over 17 measured jobs, agreeing with the executor’s 26.39 GPU-hours. The audit metadata records 25.79889 over 16 jobs. Both totals are below the 45 GPU-hour cap. [OBS:experiment/audit_codex.md] [OBS:experiment/exec_report.md] [OBS:experiment/results/jobs.jsonl] [OBS:experiment/audit.json]

Among 1,602 failed JSON retrieval outputs, 1,126 (70.29%) shared at least the first eight characters of the correct value, and 93 (5.81%) matched another record’s value. This establishes an output pattern on these draws. It does not identify the cause of a copying error. The classification diagnostic measured the gap between the two highest first-token vocabulary logits, which leaves the intended margin between valid answer labels unmeasured. Neither diagnostic enters either verdict. [OBS:experiment/results/analysis/analysis.json] [OBS:experiment/audit_codex.md] [INFER]

**Follow-up.** The cheapest check on panel sensitivity is to score the two identified nearest misses and their unchanged knapsacks on the already-frozen second panel, reporting both paired gaps as a diagnostic. A reversal would show that a first-panel loss can conceal a fresh-panel winner. Those four runs cannot estimate prevalence because the configurations were selected by first-panel performance. To resolve the 1% question, a separate preregistration needs independent band draws and an explicit definition of a detectable winner. Even with zero winners throughout, reaching a one-sided 95% upper bound of 1% on one fixed panel takes **299 draws per budget**, before any adjustment for a simultaneous guarantee. I would park C-0046 at the present sample size and send the scoped C-0038 refutation to the PI. Forty draws do not establish that the search space contains no winner. [OBS:experiment/prereg.md] [INFER]

```verdict
pass: true
claims:
  C-0038: refuted
  C-0046: open
issues:
  - issue: "Resampling the first panel establishes stability on its observed clusters, but detection of population-level ties on an independent panel remains unmeasured."
    counter_proposal: "Score the nearest miss and the unchanged knapsack at each budget on the frozen second panel and report both paired differences as a panel-sensitivity check."
    severity: minor
  - issue: "Twenty allocations per budget leave the one-sided 95% prevalence bound at 13.91%, too wide to establish the proposed 1% ceiling."
    counter_proposal: "Keep the 1% claim open unless a separately powered study can draw independent allocations and specify how winners will be detected across fresh items."
    severity: minor
```