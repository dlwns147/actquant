```review
ok_to_lock: false
issues:
  - class: D
    severity: blocking
    flip: "KILL and park C-0144 → WIN on feasibility for the copy-token comparison"
    bound: "Suppose 300 parsed UUIDs share four correct characters and then splice. If the generated reply starts with a space before the UUID and the gold continuation starts directly with the UUID, both restores can leave the space unchanged on all 300 events. Scoring that position gives d = 0 and an upper 95% bound below 0.15. At the actual suffix error, 60 disagreements would give d = 0.20 and an SE bound of 0.0258, passing both WIN gates."
    issue: "Eligibility uses the parsed value, but scoring uses the first token mismatch against a teacher-forced gold continuation. Those positions can differ. The r0 replay can reproduce the space on every event and pass its sanity check while the experiment scores reply formatting."
    fix: "Map the extracted value to its generated token span. Locate the token containing the first wrong value character, replay the exact generated prefix preceding that token, and verify that a gold next token extends that prefix along the correct value. Count only events with a scoreable copy decision."

  - class: D
    severity: blocking
    flip: "WIN and write the decisive prereg → KILL for unattainable positional recovery"
    bound: "On 300 eligible events, suppose exactly one targeted arm recovers on 60 and neither recovers on 240. Then d = 0.20 and the SE bound is 0.0258. Every WIN row passes, yet either arm can recover at most 20%. Even the upper 95% bound on the fraction recovered by either arm is below 26%, far short of C-0144's 50% positional-recovery requirement."
    issue: "Unsigned disagreement bounds the paired advantage. It discards the distinction between both arms recovering and both failing, which determines whether the second adopted prediction is attainable."
    fix: "Also record the blinded indicator that at least one targeted arm recovers. Apply its allocation-weighted upper confidence bound as a ceiling on positional recovery. Park if that ceiling is below 0.50. This keeps the signed comparison reserved for fresh prompts."

  - class: D
    severity: blocking
    flip: "WIN on decisive precision → HOLD at 300 fresh events"
    bound: "With 78 disagreements in 300 equally weighted events, the registered SE bound is 0.0294 and WIN passes. A population disagreement rate of 0.30 is within the pilot's 95% interval. At that rate, even with a true advantage of 0.15, the fresh-panel paired SE is sqrt((0.30 − 0.15²)/300) = 0.0304, above the gate."
    issue: "The variance inequality uses population disagreement. Substituting the pilot point estimate turns the claimed fresh-panel precision bound into an estimate. Distinct prompt hashes address dependence but leave this uncertainty."
    fix: "Use a confidence interval for disagreement that respects the allocation sampling and weights. Certify WIN when the interval lies within the attainable precision window, from 0.15 to strictly below 0.27. Retain KILL when the upper endpoint is below 0.15 and HOLD when precision is unresolved."
```