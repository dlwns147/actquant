# Grounding question: K1 ring codec (C-0167) feasibility oracle

## Question
At a 7 MB Gated DeltaNet (GDN) state budget on frozen Qwen3.5-4B (W4 fixed), does a fixed per-head key basis (rank r=16)
plus a 4-entry FIFO ring of recent off-subspace writes keep more of the dense state's key-conditioned readout
(||(S-S_hat)^T q||) and erase signal (||(S-S_hat)^T k||) than spending the same bytes on permanent rank (r=21 static,
same basis family), on long generated trajectories (bands 0-2K / 2-8K / 8-16K), including an open-loop rollout where
each representation's own erase prediction feeds later writes?

## Decision it serves
DEC-1218-f: run the oracle now; REJECT C-0167 (ring retired before any kernel) if the ring does not cut byte-weighted
readout + rollout write error by >= 1.5x in the 2-16K bands; otherwise build the packed state path and run the
HG7 / DB7 / HX1017 development screen (32-42 GPU-h).

## Facts (files)
- Candidate, attack, author answer: scouts/261218-0109-ChTN/candidates.md section K1 (copied here as k1.md).
- Gates: scouts/261218-0109-ChTN/gate_codex.md (PARK strong), gate_claude.md (PARK moderate; derivation against:
  median per-token decay 0.965, 9% of heads > 0.999 (E-0128 p3d); a 4-entry FIFO keeps 1-a^4 of an off-subspace
  write's integrated influence: ~13% at the median head, ~0.4% on slow heads; a ring covering one e-fold at the median
  (~28 entries x 294,912 B = 8.3 MB) breaks the 7 MB cap).
- Internal 7 MB state plans on MATH dev: P69HG7 53.5, P52DB7 46.7, HX1017 55.8; fp32 state far higher (E-0096 p4: 19-point
  PACE48 deficit vs fp32 state on the engine path).
- Nearest prior (from the gates): arXiv:2612.21548 (about 4 effective key dims of 128 in frozen Qwen3.5), arXiv:2602.04852
  (static key/query rank reduction), arXiv:2612.02307 Plane (shared value basis + adaptive residual, short output),
  arXiv:2611.14246 SinkState (adaptive low-rank fp32 state, ~19 MB), arXiv:2610.13778 ReplaySSM, arXiv:2611.33257 SWGDN.

## What the grounding should give
The strongest theory and current results on: how much of a GDN / delta-rule state's readout lives in a fixed low-rank key
subspace vs recent complement writes given per-head decay; whether a short recent buffer of complement writes can beat
equal-byte extra rank (closed-form expectation from decay a, write spectrum, and the delta-rule erase term); any result
that already settles the oracle; what the oracle must measure that theory leaves open.
