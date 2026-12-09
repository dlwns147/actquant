# Methods from findings (PI; PROCESS.md step 8 "what method does it enable")
<!-- One entry per supported claim / audited mechanism, newest first. A design goes to the next value gate as a
candidate (scripts/candidates.py <batch> --add); the gate's verdict and the experiment id are added here. -->

## C-0142 (finding, closed by E-0042)
- evidence and limits: no past non-knapsack search applied a per-head value-error screen; holds for every archived Qwen3-8B search run.
- method: none: a negative audit fact (no screen existed), so it settles that independent-head pricing changed no past choice; it enables no intervention.
- gate: n/a (kit 454d8a4 backfill, 12-09)

## C-0073 (finding, closed by E-0021)
- evidence and limits: archived grid configs overspend their caps by 0.42-0.48% at 16K (Qwen3-8B, g128, residual 128, sink 8).
- method: none: the remedy (cap-feasible grid comparator under the repo memory formula) is a comparator correction, already applied in E-0023 (grid vs knapsack tie 5.155 / 5.762); no allocation method follows.
- gate: n/a (kit 454d8a4 backfill, 12-09)
