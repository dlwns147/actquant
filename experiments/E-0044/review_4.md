```review
ok_to_lock: false
issues:
  - class: D
    severity: blocking
    flip: "WIN and write the decisive prereg → HOLD because disagreement may be below 0.15"
    bound: "Suppose two allocations yield 24 eligible events each, with disagreement on every event. The other eight yield 252 events total, with zero disagreements. Then d = 48/300 = 0.16. The registered bootstrap returns [0.16, 0.16] because every within-allocation resample reproduces the same rate and keeps the allocation weights fixed. Union recovery can exceed 0.5 throughout. Yet if the two allocations have eligibility probability 0.24 and the other eight average 0.315, variation in eligible counts alone gives an approximate SE of 0.019 for the fresh-prompt disagreement rate. Its lower 95% endpoint is about 0.12."
    issue: "The weights are estimated from 100 fresh prompts per allocation. Conditioning on the observed event counts omits uncertainty about which allocations will supply the decisive panel. That uncertainty matters precisely when disagreement differs by allocation."
    fix: "For the fresh-prompt estimand, propagate both sampling stages through the interval. Resample eligibility from all 100 prompts within each allocation, recompute the event-count weights, and propagate restore-panel sampling within eligible events. Apply the existing WIN and KILL thresholds to that interval."

  - class: D
    severity: blocking
    flip: "WIN on targeted disagreement → KILL because both restores repair the same copy steps"
    bound: "Take 300 eligible events, 30 per allocation. In each allocation both restores produce the designated gold token on 12 events. On six more, tb produces that token while ta produces a shorter token that also continues the correct UUID, such as `a` when the designated token decodes to `ab`. Both fail on the remaining 12. The single-token scorer gives d = 0.20 (95% interval approximately 0.16–0.25) and union = 0.60, passing every WIN row. At the first wrong value character, if both token lengths cover and correct that character, the two arms disagree on 0/300 events, triggering KILL."
    issue: "Eligibility allows any gold-consistent next token, but recovery compares the argmax with one designated gold token. A restore can correct the copy error and still be scored as a failure solely because its token ends earlier. The r0 replay check cannot detect this."
    fix: "Score recovery on the decoded argmax from the exact replay prefix. Credit each token that reaches the original wrong-character position and agrees with the gold value through the value characters it emits. If a correct shorter token ends before that position, continue greedy replay to the position so the same character decides recovery for both arms."
```