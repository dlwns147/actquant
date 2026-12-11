# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-10 11:35

## Now
- Method: kit 78d8888 (effort medium; executor sonnet default).
  Site container 163f1ef530de. Calls: export PATH=/root/bin:$PATH IS_SANDBOX=1
  RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh. PID 1 never reaps: no pid-chained jobs (process/memory.md).
- User 12-09: T-4 hybrid W/KV/state first, dense W+KV in parallel (Q-015; Q-018: at least half of freed lanes go to dense; PI-17 and PI-17r rejected, no dense run yet). Primary eval = long input + long output (user 12-10); T-1 per-benchmark score; hybrid baselines =
  related work; Korean replies; checks <= 30 min; never wait for the user.
- T-4 menu (user 19:55 / 20:00): W4 only (E-0076: W2 and W3 out), KV {2,3,4} (KIVI); state = per-head
  MIXED codecs only {GGA@44 4.75, GGA+PW 5.78, PACE48 6.44 b} (E-0072: uniform 6-7 b collapses); protocol Q-014
  (non-thinking 1K + 4B thinking 16K); memory regime where KV/state matter: batch >= 16 at >= 16-32K, or >= 128K at batch 1.
- E-0091 CLOSED (descriptive, no verdict): hybrid rotated W4+KV4 still -.287 on countdown 8k (cap 69-80% vs 50%); dense knap/grid frozen picks fail.
- E-0096 LOCKED: fp, kv4 DONE (PI re-score: FP 87.5, kv4 77.0, FP-kv4 +10.5 [5.0,16.0], cap 20.5 vs 9.0 %: rotation does NOT remove the termination loss); kv2p GPU 5, kv3 GPU 6 (~06:00 UTC). NEXT: finalize call. p1 done; p2 (kv4 no-rot on engine) GPUs 2/4.
- E-0097 LOCKED (C-0163): exec_1 ready (per-layer engine97 exact, memory c 0.28 GiB +-0.024, scorer 0.0019 <= 0.002). Running: new200 fp GPU 0 / kv3 GPU 7; exec_3 calib48 fp GPU 1; exec_4 arm-2 short KL + arm-6 port GPU 3. NEXT: tier freeze when E-0096 kv2p/kv3 end (92/118 of 200), arm-4 scores on calib traces, picks.
- E-0095 CLOSED: audit HOLD; clip harm only on Qwen3.5-2B (-.083, cap hits), 3.5-4B +.043, dense none; C-0162 refuted (model-specific).
- Gap scouts (user 00:10 KST): 2 batches + PI-15, 0 adopted; survey knowledge/surveys/2026-12-10-hybrid-kv-dynamic-kv-gaps.md; progressive = dynamic-KV comparator.
- E-0093 engines: dense engine93sw (packed W GEMM, B-inv), sp3 pruning + bit-plane 3-bit; hybrid engine93hq (our AWQ, KV2/3/4 + Hadamard, kv4 476 tok/s B50); engine93pg progressive in acceptance.
- PLAN (12-10 09:25): gap = knapsack/grid objectives miss long-generation failure (unfinished thinking). Order: dense table -> hybrid table -> stage 3 = long-generation-aware score in knapsack vs knapsack/grid on MATH-500 (E-0094).
- FOCUS (Q-019, user 12-10): ONE question — W + KV allocation for LONG REASONING at equal peak memory, dense 8B + hybrid
  4B. Stage 1 benchmarks (E-0087, GPU 3) -> stage 2 one baseline table -> stage 3 method vs knapsack / grid on MATH-500.
  Nothing else new starts before stage 2 ends; running jobs finish.
- Runs (2026-12-10 04:14 UTC; all lanes busy; buffer 0 adopted-untested, 0 locked; dense-search batch gave 0, next dense question from E-0085):
  - E-0090 closed (phase A no-rotation reference: fp 87.0, kv4 65.5, kv3 62.5, kv2 48.5; loss = unfinished).
  - E-0094 (stage 3): all 3 tiers done; C-0161 HELD (T1 +5.0 lb -0.7; T24a -0.7; T24c +4.0 [0.0, +8.0]; gains = termination). audit_2 RUNNING (Codex, calls/audit_2). NEXT: read audit_2 -> close (step 8).
- Portfolio: last first tests E-0084..E-0093 all on Q-019 / user requests (benchmarks, dense+hybrid stage 2, long-context cells, engine, batch validity).

## Queue
- (empty: every adopted claim is running or closed)

## Recent
- E-0087 stage 1: hybrid MATH 32K FP 87.5 vs KV2 55 (median 11K vs 22K tokens); GPQA/AIME capped on 4B; dense MATH too easy at 32K, AIME 73 vs 60. -> hybrid MATH 32K (E-0090), dense MATH (E-0089).
- E-0085 (dense 8B, MATH think 16K, n=100): fp16 84 = W4+KV4/3/2 (84-85); knapsack@5.155 74, grid@5.155 67 (cap 17/22%). Dense KV2 free; TF baselines' picks fail long reasoning. E-0088 cancelled (Q-021).
- E-0086: on 4B long thinking, asymmetric clipping costs .10 (cap .26 vs .16); AWQ-only = GPTQ = BF16 -> Q-020 stage-2 recipe AWQ-only.
