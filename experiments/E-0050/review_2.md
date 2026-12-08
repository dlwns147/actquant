```review
ok_to_lock: false
issues:
  - class: D
    flip: "Mechanism WIN → magnitude reduction wins the paired comparison"
    bound: "M1 holds residual norm fixed, so its nominal relative norm change is 0%. Matching that change makes M2 an unedited control. For example, if M1 lowers NLL by 0.001 and a reversal-preserving reduction in magnitude lowers it by 0.003, the registered contrast is −0.001 against the control but +0.002 against the magnitude edit."
    issue: "The mechanism row can pass even when reducing magnitude helps more than removing reversals. The 2% matching tolerance does not define a dose for M2."
    fix: "Give M2 a nonzero, matched edit budget. On each paired writeback, match the norm of the change from the original writeback and use that budget to reduce residual magnitude while preserving the lost and reversed counts. Verify that M2 actually reduces the norm, and define the common feasible pairs before scoring NLL."
    severity: blocking
  - class: V
    flip: "KILL DIR for the allocator → advance DIR to the adopted task test"
    bound: "DIR could solve 9 more of 300 problems at 4 bits (+3 pp), hit the cap less often, and tie at 6 bits, yet raise mean FP-trace NLL by 0.001. The positive 4-bit NLL difference triggers the registered kill even if the mechanism row also passes."
    issue: "The decision scope limits an NLL loss to the trace objective, but the kill action refutes DIR for the allocator and retains GGA. Assigning less probability to an FP continuation is compatible with generating a different correct solution."
    fix: "Split the actions. A positive trace-NLL difference rejects the trace prediction. Let paired greedy accuracy govern task advancement when the objectives disagree, retaining the registered negative upper confidence bound as a task kill."
    severity: blocking
  - class: D
    flip: "Mechanism WIN → HOLD on the direction-versus-magnitude claim"
    bound: "On the 100 intervention items, 51 paired NLL differences of −0.01 and 49 of +0.01 give a mean of −0.0002. That passes the mechanism row, although the approximate paired 95% interval is [−0.0022, +0.0018]."
    issue: "C-0146 requires a paired bound supporting reversal removal. The revised row decides the mechanism from the sign of the mean alone, so a result compatible with an advantage for either edit can establish the mechanism."
    fix: "Register the paired item-level interval for NLL(M1) minus NLL(M2). An upper bound below zero supports direction, a lower bound above zero supports magnitude, and an interval spanning zero leaves the mechanism unresolved."
    severity: blocking
```