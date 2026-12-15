All three issues of review 2 are closed in the body of `prereg.md`, and the edit created no conflict.

1. **Guardrail gate.** The Decision paragraph no longer reads the guardrail at all. Stage 2 is now labelled a separate claim that gates nothing, so a real MATH win can't be registered "unconfirmed" because of the guardrail. This is the first fix the review offered, applied as written.
2. **D peak window.** The old two-sided "D within 3 MB of 93 MB" is gone from the Lock and measure paragraph. The one-sided rule replaces it, so a D93 measured at 89 MB still qualifies.
3. **Claim scope.** The scope sentence is now in the Decision paragraph, next to the acceptance rule that it limits.

I checked for conflicts between the edited clauses. "Memory qualifies" has one definition and no other rule for it remains. The 82 MB peaks are report-only and the 93 MB peak rule doesn't touch them. The stage-2 clause says "separate claim, does not gate stage 1", which matches the Decision paragraph. The defeat rule now uses only the MATH upper bound, and the earlier "guardrail lower bound >5 pp" defeat clause is gone.

```fix_check
issues:
- {issue: 1, status: closed, clause: "Accept the claim if memory qualifies and the one-sided 95% lower bound is >0; a qualified MATH upper 95% bound ≤0 defeats it; otherwise unconfirmed. ... **Stage 2 (separate claim, does not gate stage 1).** ... it is reported as a non-inferiority estimate, not a gate."}
- {issue: 2, status: closed, clause: "Require D peak ≤ 96 MB and G peak ≥ D peak − 3 MB (one-sided: a lower D peak only disadvantages D)."}
- {issue: 3, status: closed, clause: "Scope: the claim is the state-allocation contest at K3 KV, 93 MB (D1 acceptance for that method at that budget); the joint KV:state-split claim (D-126) stays open."}
ok_to_lock: true
```
