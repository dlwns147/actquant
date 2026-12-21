# Compare PI (_pi.md) vs Codex (answer.md), 1221-2330-solution
Agreed:
- Solutions must not need the future read direction at write time: read-time residual correction, deferred commit, error feedback.
- Full-matrix error feedback for all 768 heads (INT8 12.6 MB) exceeds the 6,997,856 B budget; partial/low-bit variants only.
- Circularity: the oracle is chosen and scored on the same reads. Cheap test: cross-scoring (alternate token positions choose the basis vs
  score KL, then swap; folds keep running), pass = cross-scored oracle - random CI > 0 in both strata and >= half the self-scored gain.
Disagree (PI, with the user's standing steer 12-21 'no heuristic layer lists'):
- Codex restricts the candidate to layers 10-14 and funds it from layers 0-3 (the Wq03 menu). That is the observed layer list used as a rule.
  PI: apply the mechanism-derived change to ALL GDN heads (or choose heads by a measured, benchmark-free quantity) and fund it inside the
  global width DP at equal bytes.
- Deferred commit is close to PW/PACE (PW already keeps 8 fp8 writes but HX1017 re-encodes the old matrix every step). The mechanism says
  damage scales with the number of re-encode injections into the read subspace, so the testable claim is: commit period p reduces KL per
  byte better than spending the same bytes on width. PACE is the prior; our addition must be the mechanism-derived choice of p/heads.
Next: (1) E-0185 cross-scored circularity test on existing T/S records (small GPU). (2) E-0187: one frozen candidate, deferred commit on
all GDN heads at equal measured bytes vs HX1017+quad and vs an equal-byte width control, forced KL first, then free generation vs
HX1017+quad, GGA+PW, STEP, PACE.
