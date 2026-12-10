**Hold C-0161 for the evaluated allocations.** At T1, long-trace knapsack gained 15 correct answers across 300 paired items. Its +5.0-point gain met the point threshold, but the adjusted interval crossed zero. At T24a, it lost two correct answers, and the interval supported neither replacement nor a loss decision.

**The audit does not pass the registered deployment gate.** The cheapest B1 probe used 22.68 GiB of non-weight memory alone against a 6.235 GiB total allowance. The full-run accuracy results support a verdict under the executed memory formula. Feasibility under the registered measurement remains unverified. The narrower T1 result favors the implemented full-trace recipe over its prefix version by +5.0 points, with an ordinary 95% interval of [+0.3, +9.7].

The completed audit includes the subgroup counts, output examples, validity gates and published-method comparison. I inspected the bootstrap intervals and independently checked the primary point differences and production counts. I did not rerun the bootstrap or independently reconcile every consolidated row. [Completed audit](./audit_template.md)

```audit
pass: false
verdict: hold
interval: "Long minus old, simultaneous 95%, percentage points. T1 +5.0 [−0.7, +11.0]. T24a −0.7 [−4.0, +2.7]."
full_run_verified: true
scope: "Implemented allocation recipes on 300 paired MATH-500 items, Qwen3-8B, 16K generation cap, T1 and T24a under the executed memory formula."
published:
  - {ref: "PM-KVQ long-CoT comparisons", published: "up to 8% improvement over baselines", ours: "90.33% absolute accuracy", diff: "undefined, including uncertainty", status: "not comparable", note: "Project schedule transfer on a different model with a different estimand."}
blocking:
  - {class: D, flip: "modeled-budget hold -> unscorable under the registered deployment constraint", bound: "22.68 GiB measured non-weight memory for the cheapest B1 probe exceeds the 6.235 GiB total cap.", finding: "The substituted formula does not establish per-pick deployment feasibility.", fix: "Retain the modeled-budget result and apply the registered measurement and replacement rule before recording a deployment verdict."}
nonblocking:
  - {class: V, flip: "hold -> hold for the implemented proxy", bound: "13/24 registered exactness checks passed. Across eight traces, 29/120 component-pair orderings reversed.", finding: "The ranking guard does not establish decode-exact component costs.", fix: "Attribute the T1 recipe result to the simulated scorer and the evaluated picks."}
```