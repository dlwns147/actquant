```review
ok_to_lock: false
issues:
  - class: D
    severity: blocking
    flip: "KILL and redirect to q/k weights → proceed to the decisive cache comparison"
    bound: "On 300 events, r2 could recover 180 and r1 only 60, triggering KILL. On those same events, tb could recover 180 and ta a nested set of 120. Positional recovery would be 60%, its advantage 20 points, and the registered SE bound 0.026. Every feasibility WIN row would also pass."
    issue: "The redirect assumes weight rescue excludes selective cache rescue. Both interventions can restore the same gold argmax. Restoring additional key pairs can undo a selective rescue even when the weight restore succeeds."
    fix: "Use r1 and r2 to flag a possible weight mechanism. Before redirecting, test whether the targeted positional restore can still meet the adopted recovery and advantage criteria. If that requires a signed comparison, make it on the reserved fresh prompts."
  - class: D
    severity: blocking
    flip: "WIN on attainable precision → park the targeted contrast for lack of attainable effect"
    bound: "If ta and tb recover exactly the same 150 of 300 events, d = 0 and the SE gate passes. More generally, if population disagreement is 5%, the largest possible paired advantage in either direction is 5 points. C-0144 requires 15."
    issue: "The gate rewards agreement even when agreement rules out the proposed effect. The absolute recovery difference cannot exceed the probability that exactly one arm recovers."
    fix: "Use unsigned disagreement for both decisions. Park when its upper confidence bound is below 0.15. Require support for d ≥ 0.15 as well as adequate paired precision to proceed, and use HOLD when feasibility data leave attainability unresolved. This preserves arm blinding."
  - class: D
    severity: blocking
    flip: "WIN on attainable precision → HOLD for the planned fresh-prompt design"
    bound: "Suppose 300 eligible events come from 30 prompts, each eligible under all 10 allocations. If the same six prompts favor tb under every allocation and the rest are ties, d = 0.20. The registered bound is 0.026, but the prompt-level SE of the paired advantage is about 0.074, above the 0.03 gate."
    issue: "The 10 × 100 design permits the same lookup prompt to contribute repeatedly. Proportional allocation sampling fixes representation, but sqrt(d/300) omits covariance between responses to the same prompt."
    fix: "Assign distinct fresh prompt hashes to allocations in both studies so each selected event has an independent prompt. If shared prompts are essential, retain prompt clusters and apply the precision gate to a cluster-aware bound for the planned allocation-weighted contrast."
```