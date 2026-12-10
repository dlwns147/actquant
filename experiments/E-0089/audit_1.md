**E-0089 is unscorable for the registered stage-3 decision.** All six evaluated configurations have results on 200 items, and their accuracy, cap counts and mean token lengths agree with the published experiment tables.

Neither search ran at the high or middle tier. At the low tier, including the registered prompt reservation puts knapsack 9.50 MiB and grid 8.33 MiB over budget. Knapsack scored 82.5% and grid 78.5%, but the paired 95% interval for the difference includes zero. Grid also led on level-5 problems, 51 correct to knapsack’s 48.

The [completed audit](./audit_template.md) includes the per-level and subject breakdowns, output examples, validity gates and publication checks.

```audit
pass: false
verdict: unscorable
interval: "Descriptive knapsack minus grid +4.0 percentage points, paired 95% bootstrap [−2.0, +10.0]. No valid registered tier interval."
full_run_verified: false
scope: "Six Qwen3-8B configurations on 200 MATH development items at a 16K generation cap. The registered tier hurdles and search diagnoses remain unresolved."
published: []
blocking:
  - {class: D, flip: "Apparent low-tier knapsack hold -> unscorable", bound: "Knapsack exceeds the registered ceiling by 9,960,994 bytes and grid by 8,738,530 bytes.", finding: "The reported payload calculation omitted the prompt reservation.", fix: "Remove both picks from the low-tier comparison and apply the frozen selection rules at 16,896 reserved tokens."}
  - {class: D, flip: "Apparent high and middle hurdles of 91% and 90% -> unscorable", bound: "Zero of four registered upper-tier search cells ran. Two distinct middle-tier rivals were also absent.", finding: "The finalizer checked completeness against the reduced arm manifest.", fix: "Record both hurdles as unresolved and check coverage against every distinct feasible registered arm."}
nonblocking: []
```