## Blind analysis: E-0021 (replaying the grid picks and locking comparators under a hard memory cap), thread T12

**Summary.** E-0021 was a CPU-only replay. It ran the saved grid picker on the original 520 scored Qwen3-8B grid configurations, then picked again with a strict rule: memory at or below the cap. I rebuilt the key byte numbers myself from `results/selections.csv` before reading the exec report. The historical picker reproduces all 10 archived grid picks, and every one of them is over its nominal memory cap, so C-0073 is **supported**. That claim says the archived grid comparator breaks the charter's equal-memory rule. The strict re-selection finds a cap-feasible grid configuration at both primary targets, 5.155 and 5.762 GiB. There is one real caveat. At 5.155 GiB the replacement fits only under the repository's memory formula. Two of the three independent recounts from E-0010 (the audited historical byte recount) put it over the cap. Its validity as a comparator therefore depends on which accounting convention binds all arms, and no one has decided that yet. I am confident in the verdict on the claim. The 5.155 GiB comparator is not settled yet.

### 1. Preregistered rule and engine call
- **Prediction 1:** at least 10 of 10 archived grid identities reproduce under the saved picker. The picker takes the lowest stored calibration score J from a memory band running from the budget to 0.5% above it.
- **Prediction 2 (win row):** strict-cap re-selection makes more than 1.5 primary targets newly feasible compared with the archived picks.
- **Decision table:**
  - all identities match → reproduction recorded;
  - a cap with an eligible row → locked comparator, *flag any recount-dependent crossing*;
  - a cap with no eligible row → report the shortfall.
- **Engine call in `verdict.json`:** PROMOTE (feasible_target_count is 2 for the strict-cap rule against 0 for the archived picks). My reading agrees.

### 2. What the raw data shows
This was one deterministic enumeration with no random seeds, so there is no spread to report. All fixtures passed: the 10,000-byte known-answer case (historical rule picks 10,001 B, strict rule picks 9,999 B), the score tie, the exact-cap winner, the empty feasible set, and the decimal cap of 5,535,139,102 B at 5.155 GiB.

- **Historical replay.** All 10 labels match the archive in architecture, stored J and band count. Every archived pick is over the cap under the repository formula. At 5.155 GiB the archived pick (row 314) is 26,498,786 B over. At 5.762 GiB the archived pick (row 350) is 25,903,195 B over.
  - I checked the most lenient recount (`inv_freq_only`) myself. The archived picks are still over by about 18.1 MB at 5.155 GiB and 17.5 MB at 5.762 GiB.
  - So at both targets the archived grid picks are infeasible under every convention. C-0073's falsifier is not met.
- **Strict-cap picks at the primary targets:**

| Cap | Pick | Stored J (vs archived) | Repository slack | `rotary_cache` recount | `inv_freq_only` recount | `kivi_word` recount |
|---|---|---|---|---|---|---|
| 5.155 GiB | row 344 (163 eligible rows) | 0.044205 (vs 0.042030) | +1,812,766 B | **−308,194 B** | +10,177,310 B | **−6,053,858 B** |
| 5.762 GiB | row 89 (357 eligible rows) | 0.017532 (vs 0.017105) | +11,171,141 B | +11,086,757 B | +21,572,261 B | +973,733 B |

Positive slack means the configuration fits under the cap; negative means it is over. The 5.762 GiB pick fits under all four conventions. The 5.155 GiB pick does not.

- **Other budgets.** The strict-cap pick also crosses the cap under at least one recount at 4.953, 5.357, 5.964 and 6.165/6.166 GiB.
- **Exec report vs raw data.** The report matches every number I recomputed. The one overstatement: it calls an internal consistency check an independent re-derivation, which the audit also noted.

### 3. Verdict by the rule as written
- Both predictions are met and the claim's falsifier is not, so **C-0073 is supported**.
- The prereg asked for recount-dependent crossings to be flagged. The 5.155 GiB crossing was flagged, but it was not resolved. "Two feasible primary targets" holds only under repository accounting.

### 4. Deviations from the prereg
- **Wrapper timeout.** The submission wrapper timed out during container cleanup. The finished job was adopted after 1,027 s, which is within the 30-minute limit. No impact.
- **GPU-hours booked for a CPU job.** `jobs.jsonl` charges 1 GPU and 0.285 GPU-h to a job that ran on a CPU partition. This is a budget bookkeeping error and should be corrected.
- **Partial input-schema check.** There is no architecture-shape check. The impact is negligible because 10 of 10 hashes matched.
- **Provenance.** The Git provenance does not establish the November picker revision. The 10 of 10 match makes this moot for the replay.

### 5. Alternative explanations
- **Code bug:** weak. The known-answer fixtures and 10 of 10 hash and score matches argue against it.
- **Variance:** not applicable, since the procedure is deterministic.
- **Accounting convention:** the real open issue. The knapsack and `s0le` (the project's own J-search pick) must be held to the same convention as the grid. A replacement with 1.8 MB of slack is not robust when conventions differ by roughly 10–16 MB.

### 6. Queue
Nothing is queued for this thread, and nothing needs cancelling. E-0022 is running and I have not analyzed it.

### 7. Counter-proposal
Run a zero-GPU-hour CPU step:
1. Fix one binding memory convention for all three arms (knapsack, `s0le`, grid), using E-0010's audited recount of the knapsack and `s0le` picks at 5.155 and 5.762 GiB.
2. If knapsack and `s0le` fit only under repository accounting, keep row 344.
3. Otherwise, re-run the same first-minimum strict-cap rule at 5.155 GiB under the binding convention. There are 163 eligible rows, so a replacement with more slack almost certainly exists.
4. Lock that pick before any verdict scoring.

The 5.762 GiB comparator (row 89) can be locked now.

```verdict
pass: true
claims:
  C-0073: supported
issues:
  - issue: "The 5.155 GiB hard-cap grid replacement (row 344) fits the cap by only 1,812,766 bytes under the repository formula but exceeds it by 308,194 bytes under the rotary-cache recount and by 6,053,858 bytes under the packed-word recount, so 'both primary targets now have a feasible grid comparator' holds only if repository accounting is the convention that also binds the knapsack and s0le, which has not been established."
    counter_proposal: "Zero-GPU CPU step: take E-0010's audited recount of the knapsack and s0le picks at 5.155 and 5.762 GiB, fix one binding memory convention for all arms, and if it is not the repository formula, re-run the same first-minimum hard-cap rule at 5.155 GiB under that convention (163 eligible rows) and lock the result before any verdict scoring; the 5.762 GiB pick (row 89) fits under all conventions and can be locked now."
    severity: major
  - issue: "The job record for the CPU-only replay (Slurm job 1714686) charges 1 GPU and 0.285 GPU-hours, which overstates GPU budget use for a zero-GPU experiment."
    counter_proposal: "Correct jobs.jsonl to 0 GPUs and 0 GPU-hours and recompute the budget ledger."
    severity: minor
  - issue: "The exec report calls the verification pass a re-derivation of all 22 picks, but it only checks recorded hashes, scores and bytes against the same in-memory rows used for selection, so it is an internal consistency check, not an independent replication."
    counter_proposal: "Relabel the check as internal consistency; the 10-of-10 archived hash and score matches already provide the external check."
    severity: minor
```