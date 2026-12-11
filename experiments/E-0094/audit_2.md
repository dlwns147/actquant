**Hold C-0161.** Across 300 paired MATH-500 items, no tier meets the registered rule to replace the old knapsack objective or declare a loss. At T1 the full-trace gain reaches the required **+5.0 percentage points**, but its adjusted 95% interval includes zero. The separate full-trace versus prefix comparison favors full trace at T1 only.

The deployment measurements narrow what can be used in practice. The full-trace pick exceeds the tolerated allocated-memory cap by **0.320 GiB at T24a** and **0.270 GiB at T24c**. Both picks fit the registered *modeled* budget.

The [completed audit](/SSD/actquant_rloop/work/rloop/experiments/E-0094/calls/audit_2/audit_template.md) includes all arm comparisons, subgroup intervals, output examples, and validity gates. The full-run rows are present. I could not certify every job exit or compare against the absent `metrics.json`.

```audit
pass: true
verdict: hold
interval: "Full trace minus old knapsack, simultaneous 95% paired-bootstrap intervals in percentage points: T1 +5.0 [-0.7, +10.7], T24a -0.7 [-4.0, +2.7], added T24c +4.0 [0.0, +8.0]."
full_run_verified: true
scope: "Production-scored Qwen3-8B answers on the common 300 MATH-500 items at a 16,384-token cap, using the implemented allocation objectives and modeled memory budgets. Replacement is unresolved on both the locked tiers and the expanded set."
published:
  - {ref: "PM-KVQ, 70B AIME-2024", published: "64.79% vs KIVI 51.88%", ours: "90.33% for the T24a schedule transfer", diff: "not estimable", status: "not comparable", note: "Different model, task, calibration and budget."}
blocking: []
nonblocking:
  - {class: D, flip: "modeled hold -> modeled hold; R24 deployment fit fails for arm 4", bound: "Allocated peak exceeds the tolerated cap by 0.320 GiB at T24a and 0.270 GiB at T24c.", finding: "Neither R24 full-trace pick fits its deployment cap.", fix: "Use measured peaks for deployment decisions."}
  - {class: V, flip: "hold -> hold for the implemented scorer", bound: "13/24 cases passed the original exactness test; 91/120 component pairs agreed in sign in the later guard data.", finding: "The evidence does not establish which picks a decode-exact objective would select.", fix: "Record the simulated objective and its failed exactness gate."}
  - {class: V, flip: "hold -> hold on production-scored accuracy", bound: "Crediting equivalent factorial expressions on item 142 alone reduces T24c full-minus-knapsack from +4.00 to +3.67 points and T1 full-minus-grid from +7.00 to +6.67.", finding: "The production grader rejects mathematically correct factorial expressions.", fix: "Qualify the endpoint as production-scored accuracy and support factorial equivalence before interpreting it as mathematical correctness."}
```