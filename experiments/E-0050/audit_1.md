**KILL for this allocator.** On 300 held-out MATH-500 problems, DIR4 delivered 15 correct answers and GGA4 delivered 57. DIR won two pairs and lost 44. The paired accuracy difference was **−14.00 percentage points**, with a 95% interval of **[−18.15, −9.85]**. Its upper bound satisfies the registered kill criterion. All five win rows missed.

The loss was concentrated in completing an answer within 4,096 tokens. Of the 44 GGA successes that DIR lost, 40 became length-cap failures and four became repetitions. The trace-NLL loss appeared in every subject, difficulty level and decode window. The mechanism remains unresolved because its interval crosses zero and the recorded budget check does not compare the two edits actually applied.

The [completed audit](/SSD/actquant_rloop/work/rloop/experiments/E-0050/calls/audit_1/audit_template.md) includes all six rows, subgroup results, output examples and validity gates. I recomputed paired normal intervals. The exact seeded bootstrap percentiles and smoke-to-full source identity remain unverified.

```audit
pass: true
verdict: kill
interval: "DIR4 − GGA4 greedy accuracy −0.1400 [−0.1815, −0.0985], paired 95%, n=300"
blocking: []
nonblocking:
  - class: V
    flip: "kill -> kill"
    bound: "Geometry's stored accuracy upper bound is −0.074. Recomputing it from its 26 pairs gives +0.010."
    finding: "Subgroup upper-bound rows reuse the full-panel standard error, which can reverse a subgroup conclusion."
    fix: "Recompute each upper bound from the paired differences in that subgroup."
  - class: V
    flip: "kill -> kill; mechanism unresolved"
    bound: "On item 2, both arms edited 4,142 of 6,350 base-feasible pairs. The recorded check places no 2% bound on the difference between the two realized edit norms."
    finding: "Eligibility depends on previous edits, and M2's budget is checked against a hypothetical M1 edit on M2's state."
    fix: "Freeze common feasible indices before scoring and verify the two realized edit norms and post-edit categories directly."
```