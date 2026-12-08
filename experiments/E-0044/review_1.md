```review
ok_to_lock: false
issues:
  - class: D
    severity: blocking
    flip: "KILL and redirect to q/k weights → proceed to the decisive cache comparison"
    bound: "On 200 events, the positional restore could recover 110 and the energy restore 40, all 40 shared. That gives 55% positional recovery and a paired advantage of 35 points. A full-key restore recovering 50/200 (25%) would nevertheless trigger KILL, even if the q/k-weight restore recovered 0/200."
    issue: "Full-key recovery is not an upper bound on selective recovery. Restoring another key pair can raise a competing token's logit enough to undo a gold-token recovery. The registered kill also drops C-0144's requirement that the weight restore recover most events before attributing failure to weights."
    fix: "When low full-key recovery would park the claim, score the two targeted restores on the same events and apply the registered positional-recovery and paired-advantage criteria directly. Require majority recovery by r2 for the weight-error redirect."
  - class: D
    severity: blocking
    flip: "WIN on attainable precision → HOLD at the proposed event count"
    bound: "At 200 events, two placebo arms that never recover a token give SE 0. The targeted arms could recover 100 and 70 disjoint events, respectively. Their difference is exactly 0.15, but its paired SE is about 0.064 and its 95% half-width is about 0.126, over twice the planned 0.06."
    issue: "Paired precision depends on how often the two arms disagree. Two random 2% restores can agree on nearly every failure while the positional and energy restores disagree frequently. The placebo gate can therefore certify precision the decisive comparison does not have."
    fix: "Estimate disagreement for the actual byte-matched positional and energy masks on feasibility events. The unsigned disagreement rate gives a conservative variance bound without revealing which arm wins. Apply the precision gate to that bound and reserve fresh events for the decisive verdict."
  - class: D
    severity: blocking
    flip: "KILL on full-key recovery → WIN on the registered pooled recovery gate"
    bound: "If the first budget supplies 300 events with 60 recoveries and the second supplies 500 with 420 recoveries, the first-come cap reports 60/300 = 20% and triggers KILL. Across eligible events the rate is 480/800 = 60%, above the win threshold."
    issue: "Allocation order determines which events receive restores. Once the first 300 slots fill, later allocations can contribute to eligibility while having zero chance to contribute to the recovery gate. Reporting a budget breakdown cannot recover those missing outcomes."
    fix: "Count eligible events in every allocation before selecting the capped panel. Sample within allocations in proportion to their event counts, retain representation for each nonempty allocation, and weight recovery rates by the observed event counts. This preserves the 300-event cap and the pooled estimand."
```