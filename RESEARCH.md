# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-09 20:20

## Now
- Method: kit 3550548 (frontier-first: process/frontier.md before any scout batch — reader running, scripts copied; dry batch is not a stop; next batch prepared while a gate runs; PARK names its missing fact;
  launch recheck after any fix). Site gs15-nas container 163f1ef530de. Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1
  RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh. PID 1 never reaps: no pid-chained jobs (process/memory.md).
- User 12-09: T-4 hybrid W/KV/state first, dense W+KV in parallel (Q-015; Q-018: at least half of freed lanes go to dense; PI-17 and PI-17r rejected, no dense run yet). Primary eval = long input + long output (user 12-10); T-1 per-benchmark score; hybrid baselines =
  related work; Korean replies; checks <= 30 min; never wait for the user.
- E-0068 comparator (4B): W4+KV4+any state codec ~fp; KV2 -.14 think; W3 collapses (saves only 0.4 of 24 GiB at 128Kx16, KV2 saves 8) -> lever = per-layer KV bits.
- T-4 menu (user 19:55 / 20:00): W4 only (E-0076: W2 and W3 out), KV {2,3,4} (KIVI); state = per-head
  MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44 b} (E-0072: uniform 6-7 b collapses); protocol Q-014
  (non-thinking 1K + 4B thinking 16K); memory regime where KV/state matter: batch >= 16 at >= 16-32K, or >= 128K at batch 1.
- FOCUS (Q-019, user 12-10): ONE question — W + KV allocation for LONG REASONING at equal peak memory, dense 8B + hybrid
  4B. Stage 1 benchmarks (E-0087, GPU 3) -> stage 2 one baseline table -> stage 3 method vs knapsack / grid on MATH-500.
  Nothing else new starts before stage 2 ends; running jobs finish.
- Runs (2026-12-10 04:14 UTC; all lanes busy; buffer 0 adopted-untested, 0 locked; dense-search batch gave 0, next dense question from E-0085):
  - E-0081 done (clip-instead-of-GPTQ W4: -.107 on thinking; hybrid W4 stays) -> GPUs 0,2: E-0086 (clipping or GPTQ?; exec_1). GPU 1: E-0083 (screening, to ~07:30; autofinal).
  - E-0082 done (KV term adds nothing over GGA; C-0154 parked). GPU 3: E-0087 hybrid RUNNING (to ~11:40). Its dense half: `bash experiments/E-0087/code/launch.sh dense <gpu>` on the first EMPTY GPU (needs ~90 GiB). PI-18 rejected.
  - GPUs 4,5: E-0084 RUNNING (KV3 cell, since 03:34) -> finalize. GPUs 6,7: E-0085 RUNNING (DENSE ladder, to ~07:15; autofinal).
- Portfolio (last six first tests): hybrid KV E-0079, E-0084; hybrid memory E-0080; hybrid state E-0082; benchmarks (user)
  E-0083; dense W+KV E-0085. Longest-waiting goals: T-1 per-benchmark score, dense search method (T-2) -> the next
  discretionary test goes there. User directions, scope: hybrid main (raises, not "only"); dense W+KV (adds, Q-018: at
  least half of freed lanes); long input + long output (raises); AWQ clipping (bounded: E-0081, E-0086).
- Open claims under test: none. Parked today: C-0152, C-0153 (Q-016), C-0155, C-0156, C-0157, C-0158.
- Kit issues to send: process/kit_issues_pending.md.

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0080: measured packed peak; KV saving real only with chunked prefill; progressive = KV2 at long input. E-0079: C-0160 dropped; KV3 costs 1/8 of KV2 on fixed text.
- E-0070 HOLD (audit pass): released layer-0 state error persists through historical KV on 4B (PRICE both sources; dominant on PG-19 only).
- E-0074 (C-0157 parked): protect slow-tau heads (.16 over fast); weight-only tau suffices.
- E-0076 (user W2/W3, 4B nothink): W2 collapses under every quantizer (0-.18); W3-AutoRound .84 vs W4 .867.
- E-0075 (C-0158 parked): second-order error model predicts held-out loss no better than GGA diagonal.
- E-0073 (C-0156 parked): stop-position score fails; whole-trace dNLL ranks cap rates (rho .77-.93).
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
