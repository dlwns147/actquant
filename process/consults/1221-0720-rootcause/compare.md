# Compare PI vs Codex, 1221-0720-rootcause (12-21 07:4x)
Agreed: move from variant scoring to causal interventions; competing mechanisms (dead-band update loss in slow heads; biased/correlated
writeback error; prompt-written component loss; norm blow-up; attention/state mismatch); a confirmed mechanism defines the cost term;
stop cost re-scorings on swap panels.
Taken from Codex (differs from PI): (1) first experiment = same-history branching with full state swap both ways at fixed points
(after prefill, before/after loop onset, before answer switch) on ~48 stored histories, measuring </think>/EOS, required-key, repeat
scores and short free branches: gives WHEN and the effect ceiling before any decomposition (PI started from dead-band restore).
(2) a constant bias in a contracting state saturates; E-0180's blow-up needs an amplification path (scale/clip/feedback) to be measured,
so the PI's linear-bias story is not yet the explanation. (3) decomposition (lost-update only vs order-shuffled error vs norm fix) only
at the first-divergence layer, two best candidates on fresh histories, plus reverse injection. (4) rule transplant with paired prompts
(state-difference component donor -> receiver). (5) E-0183 limited to localization, block-combination scoring stopped; E-0182 read once,
no escalation; E-0181: finish the frozen R2H rerun already running, no new kernel variants until a causal effect is reproduced.
PI kept: dead-band lost-update restore as one of the two decomposition arms.
