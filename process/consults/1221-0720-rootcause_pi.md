# PI (blind) 1221-0720-rootcause
Main hypothesis H1 (dead-band update loss): in slow-decay GDN heads the per-token update beta v k^T is smaller than half a 2-bit step,
so nearest rounding re-encodes the old state and the update is lost; the state stops recording what was just generated ("already
said") and the prompt constraints written early get no reinforcement -> repetition loops and, when the slow heads are cut further
(B2), loss of prompt-required structure. Quad makes small updates survive in expectation (dither) -> fewer caps; linear subtractive
phase adds a constant bias -> divergence. Nearest prior: Preserving Updates 2610.15709 (update loss with low-rank buffer), stochastic
rounding stagnation (Croci 2022).
Rivals: H2 accumulated drift/bias (not loss) of long-memory components; H3 error at the prompt-end state only (prefill) propagates;
H4 sampling noise pushes into an attractor regardless of which component (any perturbation of similar norm does it).
Decisive interventions (live generation, 200 MATH, quad off = nearest at DB7 widths, FP32 shadow state):
 E1 restore ONLY the lost updates (add back the dead-band-rounded-away part of each update, keep all other rounding error): H1 predicts
    most caps vanish; H2/H4 predict little change. E2 inject matched-norm random error instead of rounding error: H4 predicts equal caps.
 E3 restore full state once at prompt end vs at 4k tokens vs never: separates H3 (prompt-end) from accumulation; plus restore after
    loop onset (persistence vs entry). E4 per-head dead-band loss fraction (replay) vs which heads E1-restored matter (head groups).
Cost implied by H1: per head and width, expected fraction of update energy below the dead band times the head's memory horizon
(1/(1-alpha)) times readout sensitivity.
Keep: E-0183 block restore (it is a localisation intervention) and E-0181 (codec engineering, side). Stop: further cost-variant
re-scorings on swap panels after E-0182 is read.
