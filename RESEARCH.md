# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-09 20:20

## Now
- Method: kit f4260b3 (frontier-first: process/frontier.md before any scout batch — reader running, scripts copied; dry batch is not a stop; next batch prepared while a gate runs; PARK names its missing fact;
  launch recheck after any fix). Site gs15-nas container 163f1ef530de. Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1
  RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh. PID 1 never reaps: no pid-chained jobs (process/memory.md).
- User 12-09: T-4 hybrid W/KV/state first, dense W+KV in parallel (Q-015); T-1 per-benchmark score; hybrid baselines =
  related work; Korean replies; checks <= 30 min; never wait for the user.
- E-0068 comparator (4B): W4+KV4+any state codec ~fp; KV2 -.14 think; W3 collapses (saves only 0.4 of 24 GiB at 128Kx16, KV2 saves 8) -> lever = per-layer KV bits.
- T-4 menu (user 19:55 / 20:00): W {2,3,4} (W2 via AWQ asym+clip or AutoRound), KV {2,3,4} (KIVI); state = per-head
  MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44 b} (E-0072: uniform 6-7 b collapses); protocol Q-014
  (non-thinking 1K + 4B thinking 16K); memory regime where KV/state matter: batch >= 16 at >= 16-32K, or >= 128K at batch 1.
- Runs (20:20):
  - E-0068 DONE (comparator table). GPU 0 idle.
  - GPU 3: E-0070 (C-0154, 4B decides; launch_3 ok, since 17:39, ~10 GPU-h) -> finalize -> score -> audit.
  - GPUs 4,5: E-0073 (C-0156): arms-g4b on GPU 4 + arms-g5b on GPU 5 (21:05; g5 died with the predicted OOM); finalize.sh runs at the end of arms-g4b (its g5 wait times out ~00:10) -> PI may run finalize.sh once both have EXIT.
  - GPUs 1,6: E-0074 (C-0157; chains g1, g6 to ~23:00; g7 done) -> exec_2. GPU 7 idle.
  - Idle 0,4,7: frontier.md done; PI-13 (role-based per-layer hybrid KV) + lossy-restore candidate in Codex gate (hybridkv-VvPz); batch frontier-score (T-1 + dense rows) running.
  - GPU 2: E-0075 (C-0158) E-0075-pipe running since 20:00, ends ~00:15 (finalize.sh at its end) -> PI reads conditions.
- Open claims under test: C-0154, C-0156, C-0157, C-0158 (T-4). Parked today: C-0152, C-0153 (Q-016), C-0155.
- Kit issues to send: process/kit_issues_pending.md.

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0072 (C-0155 parked): uniform 6-7 b state collapses (rtn6 .05, weyl7 .39); anchored scale -> 0; mixed per-head
  4.75-6.4 b reaches fp — head allocation > average width.
- E-0069 feasibility (C-0154): a released layer-0 4-bit state error leaves a tail; KV-only swap removes .66, reciprocal
  carries .56; layers 1-2 / 20 no tail -> E-0070.
- E-0067 feasibility (C-0153 parked, Q-016): Weyl fails at 4.75 b; GGA+PW / PACE48 ~ fp at 8K; PW gain in short-tau heads.
- E-0066 done: non-thinking 1K protocol (Q-014); KV2 / S8 gaps ~0 on short answers, grow with generation length.
- E-0064 HOLD (audit pass): Weyl-8 recovers 80% of EF-8 on 4B but caps more; failures = unfinished thinking.
- E-0065 feasibility: KV2 Jensen bias group-constant, corrections ~0 -> C-0152 parked.
- E-0062 done (audit pass): within-cap J rho -0.25..0.39; bytes > J in 10/12; 10-37% of within-cap pairs separable.
- E-0061 done (audit pass): 2B W4/KV3 ~ref; W3 / KV2 keep retrieval, collapse GSM8K; W2 malformed; AWQ+GPTQ >> RTN.
- Gates today: ~30 candidates, adopted C-0151, C-0153..C-0158 (+ merges); PM-KVQ / length-prediction / dense
  dynamic-KV lines rejected (progressive ties a perfect predictor; static separable).
