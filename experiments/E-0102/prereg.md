# E-0102 — PoC (PI-20): does promoting recent-KV precision at loop onset break KV2 repetition loops on Qwen3.5-4B long thinking?
kind: PoC (D-074 / D-075: launched at smoke; the value gate runs in parallel, scouts/261212-0433-pi-termination).
- Units: every E-0097 uniform-KV2 row (T/uniform, 400 items, W4 awqclipstd, fp32 state) that ended cap_open_think with a
  repetition loop; loop onset = first position where the last-256-token n-gram repeat ratio crosses the threshold the
  executor fixes on 20 rows NOT used later (recorded). Prefix = tokens up to onset - 64.
- Arms from the same prefix (8 sampled continuations per prefix, per-unit seeds shared, cap = remaining budget to 32,768,
  max 8,192 here): (c) unchanged KV2; (a) promote: the most recent W = 512 tokens' KV re-encoded from a bf16 shadow ring
  at 8 bit for the rest of the continuation (the ring is kept for the last W tokens only); (b) matched random-time
  promotion: same W and bytes, applied at a random position of the same prefix's earlier half; (d) fp KV from onset
  (upper bound, not deployable).
- Outcome: finished within the continuation, answer correct (E-0087 scorer), loop re-entry.
- Predictions: WIN: (a) - (c) finish rate >= +15 points and (a) - (b) >= +10 with paired lower bounds > 0; KILL: (a) - (b)
  upper bound < +5. Trace-clustered paired bootstrap.
- Budget <= 10 GPU-h; gs15 free GPUs first, Slurm RTXPro6000 next; packed engine (fast engine if accepted).
