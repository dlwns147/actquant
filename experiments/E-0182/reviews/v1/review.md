1. **The replay inputs may violate the benchmark-free requirement.** `experiments/E-0180/code/p1all180.sh:5–7` explicitly uses a Zebra capture alongside DeepScaleR. `step.md` promises no benchmark items anywhere in the cost. Freeze a provenance-checked manifest of four non-benchmark captures before computing or selecting costs.

2. **The resolution rule will manufacture winners.** `step.md` calls differences above 2 pp resolved. On 40 structured prompts, one discordant item already moves the rate by 2.5 pp. Use paired uncertainty over items, report discordant counts, and leave uncertain comparisons unresolved. `experiments/E-0159/report.md:12` already documents substantial precision requirements for small effects.

3. **Noise gain omits the temporal dependence being investigated.** `step.md` sums propagated individual residual energies, dropping cross-time terms. `experiments/E-0180/log.md` records coherent re-encoding drift under subtractive Weyl. On the same replay, compare the diagonal energy sum with the squared sum of propagated signed residuals. Their discrepancy directly tests whether the independence approximation changes width rankings.

4. **Freeze the actual memory constraint.** `experiments/E-0178/report.md:13` reports 6,998,368 B, while `experiments/E-0180/log.md` records 6,997,760 B. Reconcile the 608-byte difference and require identical deployed ledger totals for all six plans before generation.

5. **Specify how conflicting outcomes change the next step.** `experiments/E-0178/report.md` records B2 gaining 6.2 pp on MATH while losing 61.7 pp on ZebraLogic. Freeze separate exit and structure rankings, a conflict rule, and what qualifies G for subsequent allocation testing. This is a useful G-80 diagnostic, but cannot establish superiority over published methods at equal measured memory (`CHARTER.md:8–14`, `process/goal_sources.md`, G-80).

6. **The fallback exceeds the investigation budget.** `log.md` grants 14 GPU-h. `step.md` estimates 3.5 GPU-h initially plus 15 GPU-h for escalation. Define an affordable fallback or explicitly stop unresolved pending a budget increase.

```
points: [
  Verify benchmark-free provenance of all replay captures.
  Replace the 2 pp resolution threshold with paired uncertainty.
  Test cross-time contributions to noise gain on replay.
  Reconcile the two HX1017 byte ledgers.
  Freeze outcome-conflict and advancement rules.
  Bound escalation within the approved GPU budget.
]
would_start: yes after freezing a verified benchmark-free replay manifest
```