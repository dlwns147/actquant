**KILL for the locked picks at 5.762 GiB.** Both searches selected `dep6`. All 1,326 paired cluster differences were zero across all six tasks. The win row missed its threshold by 2 percentage points, and the kill row cleared its threshold by 2 points. Both row intervals recompute to **[0, 0] pp**.

The winning edge was the only member of its permutation stratum, so both searches retained its measured score. The experiment excludes a two-point gain for these locked picks while leaving open whether that dependency helped both searches select the winner.

Earlier scoring had exposed panel labels before the final lock. I independently checked that the registered objective minimum selected `dep6` in both arms. The full audit records the task breakdown, output examples, platform change and verification limits. [Completed audit](audit_template.md)

```audit
pass: true
verdict: kill
interval: "Macro difference 0 pp. Registered one-sided 95% lower and upper bounds both 0 pp. Each row's 95% interval is [0, 0] pp."
blocking: []
nonblocking:
  - class: V
    flip: "kill -> kill (locked picks)"
    bound: "Edge 922 was alone in its stratum and retained its score of 0.256103515625 in both arms. Five of eight finalists were shared."
    finding: "The winning edge's dependency score survived the matched permutation, leaving its contribution to selection unresolved."
    fix: "Record the exclusion of a two-point gain for these locked picks at this cap and backend."
```