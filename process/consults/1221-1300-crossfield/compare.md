# Compare PI (_pi.md, blind) vs Codex (answer.md), 1221-1300-crossfield
Agreed: four fields map (control, RL/imitation, signal processing, numerics); trajectory-branching (DAgger) explains future-only; error direction
relative to READ (query) matters more than error size; codec change (task-based / readout-preserving quantisation) is a real alternative to bits.
PI corrected by Codex:
- Data-rate theorem does not give per-head bits here: A_t = a_t(I - b k k^T) is non-expanding when 0<=a<=1, 0<=b||k||^2<=2 (to verify at runtime),
  so there are no unstable modes; PI's "long-memory heads need more bits" is not implied. Failure comes from ongoing injection x output sensitivity.
- "Remaining noise helps (exploration)" cannot be the general account of all<subset: in Exp 3 all-layer restore beats {11,12,14}.
Codex adds: first-divergence token swap (state kept, token swapped) to separate path change vs state; signed re-injection of outside-J error at the
first divergence; one-write vs last-few-writes vs short-window precision to test single-write hypothesis; task-based quantisation (Shlezinger).
Open: whether read-direction protection is implementable at write time (next query unknown at write); both say widths must come from write
interventions, not layer restore scores.
Ranked plan for E-0185: (1) runtime check of A_t range + read-direction decomposition of per-write error (parallel vs orthogonal to next q,
vs random of equal norm); (2) 2x2 + first-divergence token/error swaps for all<subset; (3) one-write vs window precision.
