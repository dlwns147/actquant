## K2
- title: Head-mixed state codec + per-cap static pick as the D1 method, contested against PACE as well as the published KV/state methods
- Claim: the D1 win sits in the cell, not the schedule: K3 KV + head-mixed state (S20/S30, per-head precision chosen once from measured unit costs, the one-search front read at each cap) beats KIVI g128 (fp32 state), GGA+PW, PM-KVQ and PACE-4 / PACE-4/8 (arXiv:2610.29545, StateQuant code) at equal measured runtime memory on long-output MATH (cap 16K), with no long-input loss.
- Evidence: fp32 state is the worst static cell at 96 MB (E-0132 p3 fresh: LS20 − K3-fp32 +6.2±2.3); S20 wins only through freed pool bytes (E-0130); every time-varying plan ties the best static cell (E-0124, E-0128 p3h/p4, E-0132 p3).
- Unit: paired item rows, fresh 120 + dev 120 (E-0132 p3/p4) at 96 / 128 / 160 MB, 2 seeds.
- Byte ledger (repair to the attack): every arm is charged resident codes + scales/zero points + recent windows + conv state + queues/buffers (PACE INT8 buffer, GGA pure-write window) + peak kernel scratch + per-head scale metadata of S20/S30; LS-type switches charge their transient peak. Cells that exceed the cap at peak are infeasible.
- Arms: best search-picked static cell (K3 x {S20, S30, fp32, PACE-4, PACE-4/8 state}, PACE entering the SAME one-search front as a state option) vs KIVI g128, GGA+PW, PM-KVQ, PACE-4 with KIVI K3. If PACE is the better state codec, the method adopts it as a front option (the claim is the front + per-cap pick, not S20 itself).
- WIN: best front pick − best published baseline (incl. PACE+K3) >= +3 pt at 96 and 128 MB, simultaneous paired lower bound > 0 over 240 items; LongBench long-input within 1 SE.
- KILL: < 1 SE at either cap, or the pick is a published recipe (e.g. PACE+K3 itself) -> no D1 method from this candidate; or long-input loss.
- Cost: published baselines on fresh 120 already running (E-0132 p4, <= 6 GPU-h); PACE port + smoke <= 4 GPU-h; LongBench guardrail ~3 GPU-h.
