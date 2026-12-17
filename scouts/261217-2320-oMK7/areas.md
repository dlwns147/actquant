- Direction: process/decisions_calls/1218-areas3
- Areas (slice keys): recurrent state; gated deltanet; linear attention; observability; write policy; low-rank
- Topics (Codex areas, 1218-areas3): (1) how state error reaches the output: observability-Gramian allocation (2609.30950) and
  window-corrected Fisher (2612.12939), frontier state rows 7-8; (2) precision cost under a write policy: periodic writes and buffers
  (PACE 2610.29545), error injection / propagation recursion (STEPQuant 2609.38169), with state-dependent scales and several write paths,
  frontier rows 2-3; (3) structural state compression and residual bit allocation: shared value basis + adaptive residual (Plane
  2612.02307), which later reads see the off-basis error, frontier row 9.
- Scope: STATE side of D1 only (G-81: a state mixed-precision cost model that beats GGA+PW, PACE, STEPQuant, LoReS modeling); candidates
  are mathematical models grounded in the newest papers' limits (G-76, G-77); experiments only where the model needs them (D-138).
- New fact: stb1 (ex-ante low-width blow-up criterion) closed negative 12-18: feature-region intervals 2.8x too wide (E-0143 p1); windowed
  transition-norm bound K_T >= 111 > sqrt(99) on all cells (E-0143 p2); cause note: a 4-bit implementable branch with exact prefill and
  constant decay reaches relative radius a^-t (2.12 at 4,096, 20.1 at 16,384), so the admissible input set cannot exclude repeated
  same-direction injection. srp1 replay price: same choice as Eq. 8 (E-0139 p4). E-0142: fp32 state from 4K +29.9 points over the 7 MB plan.
- Families: (a) gradient-weighted allocation (GGA+PW 2610.39931); (b) lifetime / window-corrected importance (2612.12939, STEPQuant);
  (c) forward observability weights (2609.30950); (d) structural bases (Plane). Excluded: KV-only methods; norm-bound stability criteria (stb1 closed).
