# PI's own answer (before Codex), 12-20 17:2x, user G-112
Facts: E-0177 finished accuracy unchanged (|d| <= 1.2) in every MATH contrast; all gains are fewer caps. E-0176: state error explains
0.91-0.95 of the cap gap; ~half MATH caps loop. So yes: non-termination is the dominant failure channel at these budgets.
DP itself is exact for an additive cost; the heuristic part is the cost (Eq. 8 = local output distortion), which E-0169 shows misorders.
Proposal: make the cost a termination hazard. Per head h and width b: c_h(b) = d/d(noise) of a benchmark-free loop/derail statistic,
measured teacher-forced on long reasoning traces of non-benchmark prompts: (i) probability mass on repeating an earlier n-gram
(copy/loop attractor), (ii) suppression of the end-of-thinking / answer tokens at points where the clean model would close.
Accumulated state noise under subtractive dither ~ Delta_h(b)^2/(12(1-a_h^2)) per head, so measure the hazard response once per head
to a calibrated noise injection and scale by width analytically (no per-width generation). Check: predicts cap rate ordering of
held-out plans (HX1017, DB7, R6, G7, E-0177 arms: 9 plans with measured cap rates already) before any DP.
Risk: caps may be caused by early reasoning drift, not a local loop/close hazard (E-0176 restore was whole path); a teacher-forced
statistic cannot see trajectory divergence. Prior: A1 (per-head free-generation pricing) cost >= 164 GPU-h, closed.
