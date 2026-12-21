# Compare PI (_pi.md, blind) vs Codex (answer.md), 1221-1235-mechcost
Agreed:
- Layers 10-14 / 20-23 are observations; E-0184 is used only to reject a candidate, never to fit it (also user steer 12-21).
- First candidate = propagated per-write codec error weighted by output sensitivity (PI "A" ~ Codex C_A: Fisher/KL of summed propagated writes, VJP shared over heads).
- Donor and late-layer format effects must be predicted together; termination and answer windows checked separately.
- All-layer < subset anomaly needs a 2x2 (base / J exact / outside-J exact / all exact) on the same prompts+seeds, with first-divergence step.
Codex adds: B = short replay with real per-write codec, CVaR90 of JS (catches nonlinear gate/scale feedback); abandon additive per-head cost if
combined interventions flip rankings vs single ones -> group-level interaction instead.
Open / PI disagrees:
- Codex's mechanism is descriptive ("mid layers shift the path, late layers shift format tokens"); it does not say WHICH head property amplifies a
  write error. User asks for the root cause, so a property-level causal test (gate decay / write-to-state ratio / read-out weight; intervene on the
  property with layers held fixed) must precede or run beside the cost check.
- C_A on fixed tokens measures local logit change; Codex itself says termination fails via trajectory branching over many tokens. E-0182 already
  showed local cross-term costs do not fix swap ranks. Risk C_A repeats Eq. 8-type failure; B or a branching-aware measure may be needed.
Next: E-0185 plan = (1) 2x2 anomaly factorial, (2) head-property causal test, (3) C_A/C_B falsification on existing E-0184 arms. Review before GPU.
