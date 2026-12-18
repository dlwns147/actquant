```plan
goal: "G-80"
question: "Is the order that Eq. 8 misses already lost in any error measured on the reference's own tokens, and if so what weight turns an open-loop state error into its closed-loop (free-running) effect?"
theory: "missing: the link from open-loop state error to free-running behaviour. Candidate import: control-relevant model reduction (closed-loop balanced truncation, gap metric): a reduction is judged by its error weighted with the closed-loop sensitivity, so a plan with a smaller open-loop error can be worse in closed loop."
method: "none"
baseline: "GGA 2K Eq. 8 + DP, 0.638 Spearman on 210 pairs, experiments/E-0153/results/probes/p4.md; whole-plan replay 0.715, experiments/E-0155/results/probes/p2.md"
measures: "Spearman and sign of a frozen cost against stored MATH development accuracy at the 16,384 cap; accuracy is the verdict only; confirmed: G-89"
prediction: "none: no equation yet"
steps:
- {id: S1, kind: "probe", does: "CPU only, stored rows: simultaneous (max-t over all pairs, item-clustered) test of whether any pair's accuracy order reverses the frozen replay distance beyond sampling error, P69HG7 / P138C first with bit-array identity checked; plus the Spearman a perfect score could reach given the accuracy noise (item and seed split)", advances: "theory", branches: ["at least one reversal survives -> S2", "no reversal survives and the attainable ceiling is above 0.85 -> replan", "no reversal survives and the ceiling is below 0.80 -> replan"], cost: "0 GPU-h, 1 executor call"}
- {id: S2, kind: "derivation", does: "closed-loop price of a state width: what weight on the open-loop state error gives the first deviation and its growth under the plan's own tokens, what it reduces to when the loop is open (must give Eq. 8 or C_w), and the sign it forces on the surviving reversal; measurable without benchmark data", advances: "design", branches: ["a distinct per-head weight with a frozen signed forecast for a named equal-byte exchange -> S3", "reduces to an existing cost or needs an unmeasurable kernel -> replan"], cost: "1 author + 1 review call"}
- {id: S3, kind: "first_test", does: "compute the weight on non-benchmark prompts, freeze plan scores, score the 21 plans against Eq. 8 and replay, then one new DP plan at 7 MB against P69HG7 and P52DB7 on the development items", advances: "test", branches: ["the new plan wins beyond 2 SE -> replan", "it ties or loses -> replan"], cost: "up to 12 GPU-h"}
caps: {scouts: 0, derivations: 1}
running: "none"
failed_before: ["fpt1 and vsp1: the generic stopping identity needs a validated transition kernel, process/derivations/fpt1/review_1.md", "horizon-corrected and 16K-trace Eq. 8 lost 8.75 and 18.75 points, experiments/E-0138/results/probes/p1.md"]
against: ["S2 may end like fpt1: a weight that needs free-running transitions nobody can estimate per head, process/derivations/fpt1/review_1.md"]
alternative: "KV cost model (G-81): waits, because the user put state first and no candidate there differs from a full K/V gradient cost"
answer: "none"
```
