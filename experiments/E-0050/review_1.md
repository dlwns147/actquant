```review
ok_to_lock: false
issues:
  - class: V
    flip: "PROMOTE DIR on trace NLL → retain GGA on the adopted task criterion"
    bound: "DIR could beat GGA by 0.004 NLL and ACC by 0.002 NLL at 4 bits while solving four fewer of the same 200 MATH problems. That passes both win thresholds with a greedy accuracy change of −2 percentage points. Any 6-bit regression also passes unchecked."
    issue: "C-0146 predicts a ≥2-point macro accuracy gain on bounded-output reasoning and code, fewer cap hits, and no significant 6-bit loss. The registered decision uses only 4-bit teacher-forced NLL on FP-generated thinking traces. Even a precisely measured win can select the worse deployed allocator."
    fix: "Use the adopted paired task-accuracy and 6-bit criteria for replacement, and score cap hits from generated outputs. If this run stays MATH-only, make its decision whether DIR advances to the adopted test. A trace-NLL loss can reject DIR for the trace objective."
    severity: blocking
  - class: D
    flip: "PROMOTE the update-direction mechanism → favor the residual-magnitude account"
    bound: "With one equal-cost head upgrade available, suppose a frequent small-update head causes 0.004 NLL damage through accumulated residual magnitude. DIR protects it, while GGA and ACC protect a head causing negligible damage. DIR wins both registered contrasts even if removing reversals at fixed magnitude changes loss by zero."
    issue: "Comparing allocations tests which score chose better heads. It cannot establish why those heads needed precision. ACC can misrank a head under a true accumulation mechanism. C-0146 explicitly predicts the outcome of an intervention that separates direction from magnitude, but no arm performs it."
    fix: "Use C-0146’s paired intervention on the same heads and decode prefixes. Compare removing reversals at matched error magnitude with reducing magnitude at matched reversal count, verify both matches on the realized writebacks, and let the paired loss contrast decide the mechanism."
    severity: blocking
  - class: D
    flip: "Valid allocator win or kill → no verdict because the sanity check is undefined"
    bound: "MATH-500 has 300 items outside E-0049’s 200. Selecting the requested 200 fresh items leaves exactly zero overlapping items on which to compute the required 0.002 reproduction check."
    issue: "The baseline check and the fresh verdict panel require incompatible item selections if both use the registered panel."
    fix: "Run the GGA4–uniform4 sanity check separately on the original E-0049 items and traces against their archived contrast. Keep those items out of the fresh DIR verdict."
    severity: blocking
```