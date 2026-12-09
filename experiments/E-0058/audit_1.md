**KILL the locked comparison. C-0149 stays open.** At 8K, the only length that met the equal-spend requirement, the base produced 5 excess wrong records per 200 prompts, with a registered 95% interval of [1, 10]. The two upgrades differed on one rescue. With only five eligible errors, even complete disagreement would have met the closure rule, so the result cannot distinguish the merits of the row-selection methods.

At 32K, the base produced 16 excess wrong records per 200 [8, 25]. Both point-row thresholds fall inside that interval. The point rows give HOLD, and the producer inventory was too small for the registered equal-spend comparison.

I recomputed the point counts and inspected the registered bootstrap endpoints. The full breakdown, validity checks and source-verification limits are in the [completed audit](./audit_template.md).

```audit
pass: true
verdict: kill
interval: "Paired net wrong records per 200: 8K +5 [1, 10], 32K +16 [8, 25]. Only 8K was testable."
blocking: []
nonblocking:
  - class: V
    flip: "kill -> kill (8K feasibility only)"
    bound: "8K discordance could not exceed 5 eligible errors. Closure required 9 or fewer."
    finding: "The discordance closure supplies no independent evidence against the rounding-error row ranking."
    fix: "Record 8K as event-limited and leave the ranking's relative merit unresolved."
```