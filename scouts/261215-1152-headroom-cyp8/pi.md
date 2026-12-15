## PI candidate: head-mixed state codec + per-cap static pick as the D1 method
- Claim: the D1 win is already in the cell, not in the schedule: K3 KV + head-mixed state (S20/S30, per-head precision chosen once by the measured unit costs) beats KIVI g128 (fp32 state), GGA+PW and PM-KVQ at 96 MB (fp32 state worst cell there: LS20 +6.2±2.3 fresh) — test whether this holds at 96/128/160 MB on fresh items against all three published baselines.
- Unit: paired item rows on fresh 120 + dev 120 (E-0132 p3/p4).
- WIN: best search-picked static cell − best published baseline >= +3 pt at 96 and 128 MB, 2 SE pooled; no long-input loss (LongBench guardrail).
- Kill: < 1 SE at either cap, or the head-mixed codec loses on long input.
